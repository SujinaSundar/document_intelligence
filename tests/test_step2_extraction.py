"""Step 2 tests: 3-stage extraction router, completeness checks, fallbacks, caching, and VLM escalation."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.config import Settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import create_source_record, save_email_messages
from src.extraction.completeness import evaluate_page_completeness
from src.extraction.extractors.azure_layout import AzureLayoutExtractor
from src.extraction.extractors.base import BBox, ExtractedTable, ExtractedUnit, PageExtractionResult
from src.extraction.extractors.docling_ext import DoclingLocalExtractor
from src.extraction.extractors.vision_llm import VisionLLMExtractor, VisionPageSchema
from src.extraction.page_profiler import PageProfiler
from src.extraction.router import ExtractionRouter
from src.intake.email_parser import ExtractedAttachment, ParsedEmailMessage, ParsedEmailThread
from src.telemetry import TelemetryLogger


def _load_large_font(size: int = 28) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "C:\\Windows\\Fonts\\arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_step2_synthetic_pdf() -> bytes:
    """Build a 5-page PDF: digital+native-table, rotated scan, scanned grid table, hybrid, and chart."""
    doc = pymupdf.open()
    font = _load_large_font(28)
    small_font = _load_large_font(22)

    # Page 1: Clean upright digital page with heading + prose + native table
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((50, 60), "Q4 PROCUREMENT SUMMARY", fontsize=16)
    p1.insert_textbox(
        pymupdf.Rect(50, 90, 560, 150),
        "All purchase orders below reflect approved contract pricing in USD.",
        fontsize=11,
    )
    # Draw crisp native table lines + text for page.find_tables()
    cols = [50, 220, 380, 520]
    rows_y = [170, 200, 230, 260]
    shape = p1.new_shape()
    for y in rows_y:
        shape.draw_line(pymupdf.Point(cols[0], y), pymupdf.Point(cols[-1], y))
    for x in cols:
        shape.draw_line(pymupdf.Point(x, rows_y[0]), pymupdf.Point(x, rows_y[-1]))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()
    table_data = [
        ["Item", "Qty", "Amount (USD)"],
        ["Widget Alpha", "10", "$1,250.00"],
        ["Widget Beta", "5", "$750.00"],
    ]
    for r_i, r_vals in enumerate(table_data):
        for c_i, val in enumerate(r_vals):
            p1.insert_text((cols[c_i] + 8, rows_y[r_i] + 20), val, fontsize=10)

    # Page 2: Rotated 90-degree scanned page with clear OCR-readable text
    p2 = doc.new_page(width=612, height=792)
    scan_img = Image.new("RGB", (1200, 1600), "white")
    d2 = ImageDraw.Draw(scan_img)
    d2.text((100, 140), "SCANNED ADDENDUM NOTICE", fill="black", font=font)
    d2.text((100, 240), "Vendor invoice INV-9042 approved on 2025-11-15.", fill="black", font=small_font)
    d2.text((100, 310), "Expedited freight surcharge capped at $450.00.", fill="black", font=small_font)
    # Rotate image 90 deg CW before embedding so OCR must deskew/orient upright
    rotated_img = scan_img.rotate(-90, expand=True)
    buf2 = io.BytesIO()
    rotated_img.save(buf2, format="PNG")
    p2.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf2.getvalue())

    # Page 3: Scanned grid table page (raster image only, grid lines + text)
    p3 = doc.new_page(width=612, height=792)
    tbl_img = Image.new("RGB", (1200, 1500), "white")
    d3 = ImageDraw.Draw(tbl_img)
    d3.text((80, 70), "REGIONAL RATE SCHEDULE", fill="black", font=font)
    gx = [80, 480, 820, 1120]
    gy = [180, 260, 340, 420]
    for y in gy:
        d3.line([(gx[0], y), (gx[-1], y)], fill="black", width=4)
    for x in gx:
        d3.line([(x, gy[0]), (x, gy[-1])], fill="black", width=4)
    grid_text = [
        ["Region", "Tier", "Rate"],
        ["North", "Express", "$120"],
        ["South", "Standard", "$85"],
    ]
    for r_i, r_vals in enumerate(grid_text):
        for c_i, val in enumerate(r_vals):
            d3.text((gx[c_i] + 24, gy[r_i] + 24), val, fill="black", font=small_font)
    buf3 = io.BytesIO()
    tbl_img.save(buf3, format="PNG")
    p3.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf3.getvalue())

    # Page 4: Hybrid page (native text >= 50 chars + embedded raster image containing text)
    p4 = doc.new_page(width=612, height=792)
    p4.insert_textbox(
        pymupdf.Rect(50, 50, 560, 140),
        (
            "Native Section: Standard delivery terms apply unless modified by the "
            "embedded signed authorization stamp below."
        ),
        fontsize=12,
    )
    hyb_img = Image.new("RGB", (900, 500), "white")
    d4 = ImageDraw.Draw(hyb_img)
    d4.rectangle([10, 10, 890, 490], outline="black", width=4)
    d4.text((60, 120), "OVERRIDE CODE: ALPHA-77", fill="black", font=font)
    d4.text((60, 220), "APPROVED LIMIT: $25,000", fill="black", font=font)
    buf4 = io.BytesIO()
    hyb_img.save(buf4, format="PNG")
    p4.insert_image(pymupdf.Rect(60, 200, 520, 520), stream=buf4.getvalue())

    # Page 5: Scanned Bar Chart page (large non-text graphic bars -> Stage 3 VLM escalation)
    p5 = doc.new_page(width=612, height=792)
    chart_img = Image.new("RGB", (1200, 1500), "white")
    d5 = ImageDraw.Draw(chart_img)
    d5.text((100, 80), "QUARTERLY SPEND CHART", fill="black", font=font)
    # Draw thick solid chart bars (large graphic ink not covered by OCR text boxes)
    d5.line([(150, 300), (150, 1100), (1050, 1100)], fill="black", width=6)
    d5.rectangle([240, 650, 380, 1095], fill="black")
    d5.rectangle([480, 450, 620, 1095], fill="black")
    d5.rectangle([720, 350, 860, 1095], fill="black")
    buf5 = io.BytesIO()
    chart_img.save(buf5, format="PNG")
    p5.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf5.getvalue())

    return doc.tobytes()


def test_completeness_catches_partial_ocr_low_conf_and_table_anomalies() -> None:
    # Create a PNG with > 3% ink
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in range(40, 340, 30):
        draw.rectangle([40, y, 360, y + 14], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 1. Sparse OCR (< 10 chars with > 1.5% ink) + uncovered ink
    sparse_res = PageExtractionResult(
        physical_page_num=1,
        extractor="docling",
        extractor_version="test",
        units=[
            ExtractedUnit(
                unit_type="text",
                content_text="OK",
                bbox_json=BBox(x0=40, y0=40, x1=80, y1=60, coord_space="image_px", width=400, height=400),
                confidence=0.92,
                extractor="docling",
            )
        ],
        mean_confidence=0.92,
    )
    rep_sparse = evaluate_page_completeness(sparse_res, png_bytes)
    assert rep_sparse.needs_escalation is True
    assert "sparse_text_high_ink" in rep_sparse.reasons
    assert "incomplete_bbox_coverage" in rep_sparse.reasons

    # 2. Table anomaly (high empty cell ratio / mismatched columns) + low confidence
    bad_tbl_res = PageExtractionResult(
        physical_page_num=1,
        extractor="docling",
        extractor_version="test",
        units=[],
        tables=[
            ExtractedTable(
                flattened_headers=["A", "B", "C"],
                rows_json=[["1", "", ""], ["", "", ""]],
                row_count=2,
                col_count=3,
                bbox_json=BBox(x0=30, y0=30, x1=370, y1=360, coord_space="image_px", width=400, height=400),
                confidence=0.70,
                extractor="docling",
            )
        ],
        mean_confidence=0.70,
    )
    rep_tbl = evaluate_page_completeness(bad_tbl_res, png_bytes)
    assert rep_tbl.needs_escalation is True
    assert "table_anomaly" in rep_tbl.reasons
    assert "low_confidence" in rep_tbl.reasons


def test_azure_quota_fallback_to_docling_and_vision_retry_cap(tmp_path: Path) -> None:
    # 1. Azure 429 triggers fallback to DoclingLocalExtractor
    def _azure_429_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    settings = Settings(
        local_only=False,
        azure_doc_intel_endpoint="https://example.cognitiveservices.azure.com",
        azure_doc_intel_key="fake-key",
        gemini_api_key="fake-gemini-key",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    azure_client = httpx.Client(transport=httpx.MockTransport(_azure_429_handler))
    azure_ext = AzureLayoutExtractor(settings=settings, http_client=azure_client)

    # 2. Vision LLM mock: first call truncated (finishReason=MAX_TOKENS), second call succeeds
    vlm_calls = {"count": 0}

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        vlm_calls["count"] += 1
        if vlm_calls["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "MAX_TOKENS",
                            "content": {"parts": [{"text": '{"units": [], "confidence": 0.9}'}]},
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 120},
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "units": [
                                                {
                                                    "unit_type": "chart",
                                                    "content_text": "Q1=$450, Q2=$650, Q3=$750",
                                                    "bbox_norm": [60, 40, 920, 800],
                                                }
                                            ],
                                            "tables": [],
                                            "confidence": 0.94,
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 520, "candidatesTokenCount": 140},
            },
        )

    telemetry = TelemetryLogger()
    vlm_client = httpx.Client(transport=httpx.MockTransport(_gemini_handler))
    vision_ext = VisionLLMExtractor(settings=settings, telemetry=telemetry, http_client=vlm_client)

    pdf_bytes = _build_step2_synthetic_pdf()
    router = ExtractionRouter(
        settings=settings,
        telemetry=telemetry,
        azure_extractor=azure_ext,
        vision_extractor=vision_ext,
    )
    result = router.extract_pdf_bytes(pdf_bytes)

    assert len(result.pages) == 5
    # Page 1: PyMuPDF digital + native table
    p1 = result.pages[0]
    assert "pymupdf" in p1.selected_tool
    assert p1.status == "completed"
    assert len(p1.extraction.tables) >= 1
    assert p1.extraction.tables[0].detected_unit == "USD"

    # Page 2: Rotated scan -> Azure 429 fell back to docling/RapidOCR and extracted text!
    p2 = result.pages[1]
    assert "docling" in p2.selected_tool
    p2_all_text = " ".join(u.content_text for u in p2.extraction.units).upper()
    assert "INV-9042" in p2_all_text or "SCANNED ADDENDUM" in p2_all_text

    # Page 3: Scanned grid table -> extracted table rows
    p3 = result.pages[2]
    assert len(p3.extraction.tables) >= 1 or any("Express" in u.content_text for u in p3.extraction.units)

    # Page 4: Hybrid page -> native text + OCR from embedded image
    p4 = result.pages[3]
    p4_text = " ".join(u.content_text for u in p4.extraction.units)
    assert "Standard delivery terms" in p4_text
    assert "ALPHA-77" in p4_text or "25,000" in p4_text

    # Page 5: Bar chart -> escalated to VisionLLM, retried once after MAX_TOKENS, succeeded
    p5 = result.pages[4]
    assert p5.escalated_to_vlm is True
    assert p5.status == "escalated"
    assert vlm_calls["count"] == 2
    assert any("Q2=$650" in u.content_text for u in p5.extraction.units)

    # Verify second run uses SHA-256 PNG cache (zero additional VLM calls)
    result_cached = router.extract_pdf_bytes(pdf_bytes)
    assert vlm_calls["count"] == 2
    assert result_cached.pages[0].extraction.from_cache is True


def test_step2_postgres_persistence_and_no_silent_drop(tmp_path: Path) -> None:
    # Point Ollama to an unreachable port with LOCAL_ONLY=true so chart page cannot reach VLM
    # -> must record explicit 'needs_review' (or 'failed') in page_manifest, never silently drop!
    settings = Settings(
        local_only=True,
        ollama_base_url="http://127.0.0.1:39997",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    settings.ensure_directories()
    apply_schema(settings=settings)

    pdf_bytes = _build_step2_synthetic_pdf()
    thread = ParsedEmailThread(
        email_filename="step2_test.eml",
        subject="Step 2 Extraction Verification",
        messages=[ParsedEmailMessage(sender="ops@example.com", sequence_num=1, body_text="Check PDF.")],
        attachments=[],
    )
    attachment = ExtractedAttachment(
        filename="mixed_5page.pdf",
        content_type="application/pdf",
        raw_bytes=pdf_bytes,
        sha256="deadbeef" * 8,
        byte_size=len(pdf_bytes),
    )

    telemetry = TelemetryLogger()
    profiler = PageProfiler(settings=settings, telemetry=telemetry)
    router = ExtractionRouter(settings=settings, telemetry=telemetry)

    with get_connection(settings) as conn:
        telemetry.bind_connection(conn)
        source_id = create_source_record(conn, thread=thread, attachment=attachment, raw_bytes_path="in_mem")
        save_email_messages(conn, source_id, thread.messages)
        profiler.profile_pdf_bytes(pdf_bytes, source_id=source_id, conn=conn)
        doc_res = router.extract_pdf_bytes(pdf_bytes, source_id=source_id, conn=conn)
        conn.commit()

        assert len(doc_res.pages) == 5

        manifest_rows = conn.execute(
            """
            SELECT physical_page_num, selected_tool, escalated_to_vlm,
                   ink_coverage_ratio, extracted_bbox_coverage, confidence, status
            FROM page_manifest
            WHERE source_id = %s
            ORDER BY physical_page_num
            """,
            (str(source_id),),
        ).fetchall()
        assert len(manifest_rows) == 5
        for r in manifest_rows:
            assert r["selected_tool"] is not None
            assert r["ink_coverage_ratio"] is not None
            assert r["extracted_bbox_coverage"] is not None
            assert r["status"] != "pending"

        # Page 5 chart escalated when Ollama unreachable -> must be needs_review (zero silent drop)
        p5_row = manifest_rows[4]
        assert p5_row["escalated_to_vlm"] is True
        assert p5_row["status"] in {"needs_review", "failed"}

        unit_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM extracted_units WHERE source_id = %s",
            (str(source_id),),
        ).fetchone()["cnt"]
        table_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM structured_tables WHERE source_id = %s",
            (str(source_id),),
        ).fetchone()["cnt"]
        log_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ai_call_logs WHERE source_id = %s",
            (str(source_id),),
        ).fetchone()["cnt"]
        assert unit_count > 0
        assert table_count >= 1
        assert log_count > 0


def test_extractor_specific_cache_keys_and_completeness_recheck(tmp_path: Path) -> None:
    """Verify PyMuPDF DPI invariance, VLM prompt/schema/model invalidation, and fresh completeness checks."""
    # Build a 2-page PDF: Page 1 digital, Page 2 chart requiring VLM
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_textbox(
        pymupdf.Rect(50, 50, 560, 200),
        "Digital contract page with sufficient text characters for clean PyMuPDF extraction.",
        fontsize=12,
    )
    p2 = doc.new_page(width=612, height=792)
    chart_img = Image.new("RGB", (600, 750), "white")
    cdraw = ImageDraw.Draw(chart_img)
    cdraw.rectangle([100, 200, 220, 620], fill="black")
    cdraw.rectangle([300, 140, 420, 620], fill="black")
    buf = io.BytesIO()
    chart_img.save(buf, format="PNG")
    p2.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()

    vlm_calls = {"count": 0}

    def _vlm_handler(request: httpx.Request) -> httpx.Response:
        vlm_calls["count"] += 1
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "units": [
                                                {
                                                    "unit_type": "chart",
                                                    "content_text": "Bar A=100, Bar B=140",
                                                    "bbox_norm": [40, 40, 960, 960],
                                                }
                                            ],
                                            "tables": [],
                                            "confidence": 0.90,
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 60},
            },
        )

    vlm_client = httpx.Client(transport=httpx.MockTransport(_vlm_handler))

    def _make_settings(*, dpi: int, conf_thresh: float = 0.85, model: str = "gemini-2.5-flash", use_docling: bool = False) -> Settings:
        return Settings(
            local_only=False,
            gemini_api_key="fake-key",
            gemini_model=model,
            render_dpi=dpi,
            confidence_escalation_threshold=conf_thresh,
            use_docling_pipeline=use_docling,
            data_dir=tmp_path,
            raw_attachments_dir=tmp_path / "raw",
            quarantine_dir=tmp_path / "quarantine",
            extraction_cache_dir=tmp_path / "cache",
        )

    # 1. Initial run at 200 DPI
    s_200 = _make_settings(dpi=200)
    r_200 = ExtractionRouter(
        settings=s_200,
        vision_extractor=VisionLLMExtractor(settings=s_200, http_client=vlm_client),
    )
    res1 = r_200.extract_pdf_bytes(pdf_bytes)
    assert res1.pages[0].extraction.from_cache is False
    assert vlm_calls["count"] == 1

    # 2. Re-run at 300 DPI: PyMuPDF page STILL hits cache (PDF SHA-256 + page_num + config)!
    #    Meanwhile Vision LLM gets a new 300-DPI PNG hash, triggering 1 fresh VLM call.
    s_300 = _make_settings(dpi=300)
    r_300 = ExtractionRouter(
        settings=s_300,
        vision_extractor=VisionLLMExtractor(settings=s_300, http_client=vlm_client),
    )
    res2 = r_300.extract_pdf_bytes(pdf_bytes)
    assert res2.pages[0].extraction.from_cache is True
    assert vlm_calls["count"] == 2

    # 3. Same 300 DPI + same prompt/schema/model -> VLM hits cache (no new VLM call)
    res3 = r_300.extract_pdf_bytes(pdf_bytes)
    assert res3.pages[1].extraction.from_cache is True
    assert vlm_calls["count"] == 2

    # 4. Change Vision prompt -> VLM cache misses
    r_prompt = ExtractionRouter(
        settings=s_300,
        vision_extractor=VisionLLMExtractor(
            settings=s_300,
            http_client=vlm_client,
            prompt="Custom extraction prompt v2",
        ),
    )
    res4 = r_prompt.extract_pdf_bytes(pdf_bytes)
    assert res4.pages[1].extraction.from_cache is False
    assert vlm_calls["count"] == 3

    # 5. Change Vision Pydantic schema -> VLM cache misses
    class ExtendedVisionSchema(VisionPageSchema):
        extra_note: str | None = None

    r_schema = ExtractionRouter(
        settings=s_300,
        vision_extractor=VisionLLMExtractor(
            settings=s_300,
            http_client=vlm_client,
            schema_cls=ExtendedVisionSchema,
        ),
    )
    res5 = r_schema.extract_pdf_bytes(pdf_bytes)
    assert res5.pages[1].extraction.from_cache is False
    assert vlm_calls["count"] == 4

    # 6. Change Vision model name -> VLM cache misses
    s_model2 = _make_settings(dpi=300, model="gemini-2.5-pro")
    r_model2 = ExtractionRouter(
        settings=s_model2,
        vision_extractor=VisionLLMExtractor(settings=s_model2, http_client=vlm_client),
    )
    res6 = r_model2.extract_pdf_bytes(pdf_bytes)
    assert res6.pages[1].extraction.from_cache is False
    assert vlm_calls["count"] == 5

    # 7. Docling config change changes its fingerprint
    assert DoclingLocalExtractor(_make_settings(dpi=300, use_docling=False)).cache_fingerprint() != (
        DoclingLocalExtractor(_make_settings(dpi=300, use_docling=True)).cache_fingerprint()
    )

    # 8. Completeness thresholds stay OUTSIDE the cache: tightening threshold to 0.95
    #    re-evaluates the cached 0.90-confidence Vision result to partially_completed without re-calling VLM!
    s_strict = _make_settings(dpi=300, conf_thresh=0.95)
    r_strict = ExtractionRouter(
        settings=s_strict,
        vision_extractor=VisionLLMExtractor(settings=s_strict, http_client=vlm_client),
    )
    res_strict = r_strict.extract_pdf_bytes(pdf_bytes)
    assert vlm_calls["count"] == 5
    assert res_strict.pages[1].extraction.from_cache is True
    assert res_strict.pages[1].status == "partially_completed"
    assert "low_confidence" in res_strict.pages[1].completeness.reasons


def test_docling_fast_vs_docling_table_routing_singletons_and_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify has_table_signals routing, singleton converter reuse, cache keys, and fast->table escalation."""
    from src.extraction.extractors import docling_ext
    from src.extraction.page_profiler import PageProfile

    # 1. Verify two separate cached singleton DocumentConverter instances (do_table_structure=False vs True)
    docling_ext.get_docling_fast_converter.cache_clear()
    docling_ext.get_docling_table_converter.cache_clear()
    created_calls: list[bool] = []

    def _fake_create_converter(*, do_table_structure: bool) -> dict[str, object]:
        created_calls.append(do_table_structure)
        return {"do_table_structure": do_table_structure, "instance_id": len(created_calls)}

    monkeypatch.setattr(docling_ext, "_create_docling_converter", _fake_create_converter)
    try:
        fast_a = docling_ext.get_docling_fast_converter()
        fast_b = docling_ext.get_docling_fast_converter()
        table_a = docling_ext.get_docling_table_converter()
        table_b = docling_ext.get_docling_table_converter()
        assert fast_a is fast_b
        assert table_a is table_b
        assert fast_a is not table_a
        assert fast_a["do_table_structure"] is False
        assert table_a["do_table_structure"] is True
        assert created_calls == [False, True]
    finally:
        docling_ext.get_docling_fast_converter.cache_clear()
        docling_ext.get_docling_table_converter.cache_clear()

    # 2. Verify cache fingerprints distinguish docling_fast vs docling_table
    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    ext = DoclingLocalExtractor(settings=settings)
    assert ext.cache_fingerprint("docling_fast") != ext.cache_fingerprint("docling_table")

    # 3. Build scanned prose page + scanned grid-table page -> profiler + router must pick fast vs table
    doc = pymupdf.open()
    font = _load_large_font(28)
    small_font = _load_large_font(22)

    p_prose = doc.new_page(width=612, height=792)
    prose_img = Image.new("RGB", (1200, 1500), "white")
    dp = ImageDraw.Draw(prose_img)
    dp.text((90, 120), "MEMORANDUM ON SUPPLIER SLA", fill="black", font=font)
    dp.text((90, 220), "All shipments arriving after Friday require dock signoff.", fill="black", font=small_font)
    dp.text((90, 290), "Contact warehouse dispatch before noon for rescheduling.", fill="black", font=small_font)
    buf_p = io.BytesIO()
    prose_img.save(buf_p, format="PNG")
    p_prose.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf_p.getvalue())

    p_tbl = doc.new_page(width=612, height=792)
    tbl_img = Image.new("RGB", (1200, 1500), "white")
    dt = ImageDraw.Draw(tbl_img)
    dt.text((80, 70), "FREIGHT TARIFF MATRIX", fill="black", font=font)
    gx = [80, 480, 820, 1120]
    gy = [180, 260, 340, 420]
    for y in gy:
        dt.line([(gx[0], y), (gx[-1], y)], fill="black", width=4)
    for x in gx:
        dt.line([(x, gy[0]), (x, gy[-1])], fill="black", width=4)
    rows = [
        ["Zone", "Mode", "Cost"],
        ["East", "Ground", "$95"],
        ["West", "Air", "$240"],
    ]
    for r_i, r_vals in enumerate(rows):
        for c_i, val in enumerate(r_vals):
            dt.text((gx[c_i] + 24, gy[r_i] + 24), val, fill="black", font=small_font)
    buf_t = io.BytesIO()
    tbl_img.save(buf_t, format="PNG")
    p_tbl.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf_t.getvalue())
    pdf_bytes = doc.tobytes()

    profiler = PageProfiler(settings=settings)
    doc_profile = profiler.profile_pdf_bytes(pdf_bytes)
    assert doc_profile.pages[0].has_table_signals is False
    assert doc_profile.pages[1].has_table_signals is True

    router = ExtractionRouter(settings=settings)
    routed = router.extract_pdf_bytes(pdf_bytes, profiles=doc_profile.pages)
    assert routed.pages[0].selected_tool == "docling_fast"
    assert routed.pages[0].extraction.tables == []
    assert routed.pages[1].selected_tool == "docling_table"
    assert len(routed.pages[1].extraction.tables) >= 1

    # 4. Verify completeness-driven escalation docling_fast -> docling_table without unnecessary VLM
    class _MockDoclingStub:
        def cache_fingerprint(self, mode: str = "docling_fast") -> str:
            return f"stub-{mode}"

        def extract_page_png(
            self, png_bytes: bytes, *, physical_page_num: int, source_id=None, mode: str = "docling_fast"
        ) -> PageExtractionResult:
            if mode == "docling_fast":
                # Simulate missed table cells / low confidence on initial fast pass
                return PageExtractionResult(
                    physical_page_num=physical_page_num,
                    extractor="docling_fast",
                    extractor_version="stub-fast",
                    units=[
                        ExtractedUnit(
                            unit_type="text",
                            content_text="FREIGHT TARIFF MATRIX",
                            bbox_json=BBox(x0=20, y0=20, x1=150, y1=50, coord_space="image_px", width=400, height=400),
                            confidence=0.65,
                            extractor="docling_fast",
                        )
                    ],
                    tables=[],
                    mean_confidence=0.65,
                )
            return PageExtractionResult(
                physical_page_num=physical_page_num,
                extractor="docling_table",
                extractor_version="stub-table",
                units=[],
                tables=[
                    ExtractedTable(
                        flattened_headers=["Zone", "Cost"],
                        rows_json=[["East", "$95"], ["West", "$240"]],
                        row_count=2,
                        col_count=2,
                        bbox_json=BBox(x0=10, y0=10, x1=390, y1=390, coord_space="image_px", width=400, height=400),
                        confidence=0.95,
                        extractor="docling_table",
                    )
                ],
                mean_confidence=0.95,
            )

    esc_settings = Settings(
        local_only=True,
        ollama_base_url="http://127.0.0.1:39991",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache_esc",
    )
    esc_router = ExtractionRouter(
        settings=esc_settings,
        docling_extractor=_MockDoclingStub(),  # type: ignore[arg-type]
    )
    single_scan_doc = pymupdf.open()
    single_scan_doc.new_page(width=612, height=792).insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf_t.getvalue())
    forced_non_table_profile = [
        PageProfile(
            physical_page_num=1,
            page_type="scanned",
            native_text_chars=0,
            vector_drawing_count=0,
            embedded_image_area_ratio=0.85,
            text_column_count=0,
            orientation_angle=0,
            mixed_native_image=False,
            has_table_signals=False,
        )
    ]
    esc_out = esc_router.extract_pdf_bytes(single_scan_doc.tobytes(), profiles=forced_non_table_profile)
    assert esc_out.pages[0].selected_tool == "docling_fast->docling_table"
    assert esc_out.pages[0].escalated_to_vlm is False
    assert esc_out.pages[0].status == "completed"
    assert len(esc_out.pages[0].extraction.tables) == 1


def test_sparse_financial_table_high_conf_skips_escalation_and_vlm_429_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High-conf pages with sparse financial tables must not escalate; Vision HTTP 429 must backoff."""
    # 1. Sparse financial table on a high-confidence (conf >= 0.90) page with extracted text
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in range(40, 260, 40):
        draw.rectangle([40, y, 360, y + 8], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    sparse_fin_res = PageExtractionResult(
        physical_page_num=1,
        extractor="pymupdf",
        extractor_version="pymupdf-test",
        units=[
            ExtractedUnit(
                unit_type="heading",
                content_text="Statement of Financial Position",
                bbox_json=BBox(x0=30, y0=20, x1=370, y1=120, coord_space="image_px", width=400, height=400),
                confidence=0.96,
                extractor="pymupdf",
            )
        ],
        tables=[
            ExtractedTable(
                flattened_headers=["Line Item", "2024-25", "2023-24"],
                rows_json=[
                    ["Operating expenditure", "", ""],
                    ["Staff costs", "$120.0m", "$115.0m"],
                    ["Subtotal", "", ""],
                ],
                row_count=3,
                col_count=3,
                bbox_json=BBox(x0=30, y0=120, x1=370, y1=360, coord_space="image_px", width=400, height=400),
                confidence=0.96,
                extractor="pymupdf",
            )
        ],
        mean_confidence=0.96,
    )
    rep_sparse_fin = evaluate_page_completeness(sparse_fin_res, png_bytes)
    assert rep_sparse_fin.needs_escalation is False
    assert rep_sparse_fin.passed is True
    assert "table_anomaly" not in rep_sparse_fin.reasons

    # Same high-conf page with an explicit chart region must STILL escalate
    sparse_fin_with_chart = sparse_fin_res.model_copy(
        update={
            "has_figure_or_chart": True,
            "units": [
                *sparse_fin_res.units,
                ExtractedUnit(
                    unit_type="chart",
                    content_text="[Uncovered chart region]",
                    bbox_json=BBox(x0=30, y0=260, x1=370, y1=380, coord_space="image_px", width=400, height=400),
                    confidence=0.95,
                    extractor="pymupdf",
                ),
            ],
        }
    )
    rep_chart = evaluate_page_completeness(sparse_fin_with_chart, png_bytes)
    assert rep_chart.needs_escalation is True
    assert "figure_or_chart_region" in rep_chart.reasons

    # 2. HTTP 429 on VisionLLMExtractor sleeps 5-10s (or Retry-After) before single retry
    from src.extraction.extractors import vision_llm

    sleeps: list[float] = []
    monkeypatch.setattr(vision_llm.time, "sleep", lambda sec: sleeps.append(float(sec)))

    attempts = {"count": 0}

    def _gemini_429_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": {"code": 429, "message": "Rate limit"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "units": [
                                                {
                                                    "unit_type": "text",
                                                    "content_text": "Recovered after 429 backoff",
                                                    "bbox_norm": [50, 50, 900, 300],
                                                }
                                            ],
                                            "tables": [],
                                            "confidence": 0.94,
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 40},
            },
        )

    settings = Settings(
        local_only=False,
        gemini_api_key="fake-key",
        gemini_model="gemini-3.5-flash-lite",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    ext = VisionLLMExtractor(
        settings=settings,
        http_client=httpx.Client(transport=httpx.MockTransport(_gemini_429_then_ok)),
    )
    res = ext.extract_page_png(png_bytes, physical_page_num=1, img_width=400, img_height=400)
    assert attempts["count"] == 2
    assert len(sleeps) == 1
    assert 5.0 <= sleeps[0] <= 10.0
    assert res.units[0].content_text == "Recovered after 429 backoff"


def test_vision_schema_normalizes_list_heading_path_and_nested_bbox_norm() -> None:
    """Verify mode='before' normalizers handle list heading_path and nested/0-1000/malformed bbox_norm."""
    raw = {
        "units": [
            {
                "unit_type": "text",
                "heading_path": ["Section A", "", "  ", "Subsection B"],
                "content_text": "Revenue rose 12%.",
                "bbox_norm": [[130, 48, 463, 464]],
            },
            {
                "unit_type": "footnote",
                "heading_path": None,
                "content_text": "See note 4.",
                "bbox_norm": [0.1, 0.8, 0.9, 0.95],
            },
            {
                "unit_type": "text",
                "heading_path": [],
                "content_text": "Fallback bbox item.",
                "bbox_norm": "malformed",
            },
        ],
        "tables": [
            {
                "table_title": "Summary",
                "flattened_headers": ["Item", "Amount"],
                "rows": [["Total", "$100"]],
                "bbox_norm": [[50, 200, 950, 700]],
            },
            {
                "table_title": "Bad BBox Table",
                "flattened_headers": ["Col"],
                "rows": [["1"]],
                "bbox_norm": [10, 20],
            },
        ],
        "confidence": 0.94,
    }
    parsed = VisionPageSchema.model_validate(raw)
    assert parsed.units[0].heading_path == "Section A > Subsection B"
    assert parsed.units[0].bbox_norm == pytest.approx([0.13, 0.048, 0.463, 0.464])
    assert parsed.units[1].heading_path is None
    assert parsed.units[1].bbox_norm == pytest.approx([0.1, 0.8, 0.9, 0.95])
    assert parsed.units[2].heading_path is None
    assert parsed.units[2].bbox_norm == [0.0, 0.0, 1.0, 1.0]
    assert parsed.tables[0].bbox_norm == pytest.approx([0.05, 0.2, 0.95, 0.7])
    assert parsed.tables[1].bbox_norm == [0.0, 0.0, 1.0, 1.0]

    # Verify _to_page_result projects normalized [0, 1] coords accurately to norm_1000 pixel boxes
    page_res = VisionLLMExtractor._to_page_result(
        parsed,
        physical_page_num=1,
        provider="gemini",
        model="gemini-3.5-flash-lite",
        img_w=1000,
        img_h=1000,
    )
    assert page_res.units[0].bbox_json is not None
    assert page_res.units[0].bbox_json.to_image_px(1000, 1000) == (130, 48, 463, 464)
    assert page_res.tables[0].bbox_json is not None
    assert page_res.tables[0].bbox_json.to_image_px(1000, 1000) == (50, 200, 950, 700)


def test_degenerate_table_and_chart_anomaly_escalation_gate(tmp_path: Path) -> None:
    """Verify generic 7x1, sparse Col N, and high-vector chart fragment anomalies trigger escalation."""
    from src.extraction.completeness import (
        detect_table_or_chart_anomalies,
        has_degenerate_table_or_chart_anomaly,
    )
    from src.extraction.extractors.vision_llm import _VISION_PROMPT
    from src.extraction.page_profiler import PageProfile

    # Prompt instructs Vision LLM to extract charts as structured (category / x_axis, series_name, value) tables
    assert "category" in _VISION_PROMPT
    assert "series_name" in _VISION_PROMPT
    assert "value" in _VISION_PROMPT

    # Minimal clean white PNG with ink bar so completeness evaluates normally
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 40, 360, 200], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    clean_tbl = ExtractedTable(
        flattened_headers=["Plan", "Monthly Fee", "Annual Fee"],
        rows_json=[["Standard", "$1,200", "$13,200"], ["Enterprise", "$2,850", "$31,200"]],
        row_count=2,
        col_count=3,
        bbox_json=BBox(x0=30, y0=40, x1=360, y1=200, coord_space="image_px", width=400, height=400),
        confidence=0.98,
        extractor="docling_table",
    )
    assert has_degenerate_table_or_chart_anomaly([clean_tbl], [], None) is False

    # 1. Degenerate 7x1 flattened chart axis table
    flat_chart_tbl = ExtractedTable(
        flattened_headers=["30%"],
        rows_json=[
            ["25.7% 25% 23.5%"],
            ["20% 18.8% 18.2%"],
            ["15% 13.9%"],
            ["10%"],
            ["5%"],
            ["0%"],
            ["31-Mar-21 31-Mar-22 31-Mar-23 31-Mar-24 31-Mar-25"],
        ],
        row_count=7,
        col_count=1,
        bbox_json=BBox(x0=30, y0=40, x1=360, y1=200, coord_space="image_px", width=400, height=400),
        confidence=0.98,
        extractor="docling_table",
    )
    assert has_degenerate_table_or_chart_anomaly([flat_chart_tbl], [], None) is True
    reasons_1col = detect_table_or_chart_anomalies([flat_chart_tbl], [], None)
    assert any("degenerate_1col_table" in r for r in reasons_1col)

    flat_res = PageExtractionResult(
        physical_page_num=1,
        extractor="docling_table",
        extractor_version="docling-test",
        units=[],
        tables=[flat_chart_tbl],
        mean_confidence=0.98,
    )
    rep_flat = evaluate_page_completeness(flat_res, png_bytes)
    assert rep_flat.needs_escalation is True
    assert "table_anomaly" in rep_flat.reasons

    # 2. Sparse table (>= 40% empty/— cells) combined with generic auto-generated headers (Col 2, Col 3...)
    sparse_col_tbl = ExtractedTable(
        flattened_headers=["31-Mar-25", "Col 2", "Col 3", "Col 4"],
        rows_json=[
            ["Row A", "", "—", "68.1"],
            ["Row B", "—", "", ""],
            ["Row C", "", "—", "69.5"],
        ],
        row_count=3,
        col_count=4,
        bbox_json=BBox(x0=30, y0=40, x1=360, y1=200, coord_space="image_px", width=400, height=400),
        confidence=0.97,
        extractor="docling_table",
    )
    assert has_degenerate_table_or_chart_anomaly([sparse_col_tbl], [], None) is True
    reasons_sparse = detect_table_or_chart_anomalies([sparse_col_tbl], [], None)
    assert any("sparse_generic_header_table" in r for r in reasons_sparse)

    sparse_res = PageExtractionResult(
        physical_page_num=1,
        extractor="docling_table",
        extractor_version="docling-test",
        units=[],
        tables=[sparse_col_tbl],
        mean_confidence=0.97,
    )
    rep_sparse = evaluate_page_completeness(sparse_res, png_bytes)
    assert rep_sparse.needs_escalation is True
    assert "table_anomaly" in rep_sparse.reasons

    # 3. High-vector figure/chart region with unstructured axis/label fragments
    vec_profile = PageProfile(
        physical_page_num=1,
        page_type="vector_outlined",
        native_text_chars=0,
        vector_drawing_count=850,
        embedded_image_area_ratio=0.0,
        text_column_count=0,
        orientation_angle=0,
        mixed_native_image=False,
        has_table_signals=True,
    )
    frag_units = [
        ExtractedUnit(unit_type="text", content_text="0%", extractor="docling_table"),
        ExtractedUnit(unit_type="text", content_text="25%", extractor="docling_table"),
        ExtractedUnit(unit_type="text", content_text="50%", extractor="docling_table"),
        ExtractedUnit(unit_type="text", content_text="31-Mar-25", extractor="docling_table"),
    ]
    assert has_degenerate_table_or_chart_anomaly([], frag_units, vec_profile) is True
    reasons_vec = detect_table_or_chart_anomalies([], frag_units, vec_profile)
    assert any("high_vector_chart_fragments" in r for r in reasons_vec)

    # 4. Vision LLM structured output (category, series_name, value) validates cleanly & is not re-flagged
    vlm_chart_payload = {
        "units": [
            {
                "unit_type": "chart",
                "heading_path": "Workforce Turnover",
                "content_text": "Turnover trend 2021-2025",
                "bbox_norm": [50, 50, 950, 450],
            }
        ],
        "tables": [
            {
                "table_title": "Core Turnover Trend",
                "flattened_headers": ["category", "series_name", "value"],
                "rows": [
                    ["31-Mar-21", "Core Turnover", "25.7%"],
                    ["31-Mar-25", "Core Turnover", "13.9%"],
                ],
                "detected_unit": "%",
                "bbox_norm": [50, 460, 950, 900],
            }
        ],
        "confidence": 0.95,
    }
    parsed_vlm = VisionPageSchema.model_validate(vlm_chart_payload)
    assert parsed_vlm.tables[0].flattened_headers == ["category", "series_name", "value"]
    vlm_page_res = VisionLLMExtractor._to_page_result(
        parsed_vlm,
        physical_page_num=1,
        provider="gemini",
        model="gemini-3.5-flash-lite",
        img_w=400,
        img_h=400,
    )
    assert has_degenerate_table_or_chart_anomaly(vlm_page_res.tables, vlm_page_res.units, vec_profile) is False

