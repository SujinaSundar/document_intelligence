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
            gemini_vision_model="",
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


def test_canonical_objects_blueprint_and_manifest_persistence(tmp_path: Path) -> None:
    """Verify PageProfiler pre-identifies canonical regions and persists canonical_objects_json in page_manifest."""
    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    settings.ensure_directories()
    apply_schema(settings=settings)

    doc = pymupdf.open()
    # Page 1: native prose + footer + vector bar chart shapes
    p1 = doc.new_page(width=612, height=792)
    p1.insert_textbox(
        pymupdf.Rect(50, 90, 560, 200),
        "Executive narrative with sufficient native characters for lossless digital parsing.",
        fontsize=12,
    )
    for bx in (90, 170, 250, 330):
        p1.draw_rect(pymupdf.Rect(bx, 320, bx + 45, 520), color=(0.1, 0.1, 0.1), fill=(0.15, 0.2, 0.35))
    p1.insert_text((50, 745), "Annual Report Footnote 1", fontsize=9)

    # Page 2: horizontal dividers + alternating light-shaded row bands (borderless shaded table)
    p2 = doc.new_page(width=612, height=792)
    p2.draw_rect(pymupdf.Rect(50, 140, 560, 260), color=None, fill=(0.92, 0.92, 0.94))
    p2.draw_rect(pymupdf.Rect(50, 280, 560, 420), color=None, fill=(0.92, 0.92, 0.94))
    p2.draw_line(pymupdf.Point(50, 140), pymupdf.Point(560, 140), color=(0.4, 0.4, 0.4), width=1)
    p2.draw_line(pymupdf.Point(50, 270), pymupdf.Point(560, 270), color=(0.4, 0.4, 0.4), width=1)
    pdf_bytes = doc.tobytes()

    thread = ParsedEmailThread(
        email_filename="canon_test.eml",
        subject="Canonical Objects Test",
        messages=[ParsedEmailMessage(sender="ops@example.com", sequence_num=1, body_text="Check blueprint.")],
        attachments=[],
    )
    attachment = ExtractedAttachment(
        filename="canonical_blueprint.pdf",
        content_type="application/pdf",
        raw_bytes=pdf_bytes,
        sha256=("can" + "a1b2" * 16)[:64],
        byte_size=len(pdf_bytes),
    )

    profiler = PageProfiler(settings=settings)
    router = ExtractionRouter(settings=settings)
    source_id = None
    with get_connection(settings) as conn:
        try:
            source_id = create_source_record(conn, thread=thread, attachment=attachment, raw_bytes_path="in_mem")
            save_email_messages(conn, source_id, thread.messages)
            doc_prof = profiler.profile_pdf_bytes(pdf_bytes, source_id=source_id, conn=conn)
            conn.commit()

            p1_types = {r.region_type for r in doc_prof.pages[0].canonical_objects}
            assert "native_prose" in p1_types
            assert "chart_or_figure" in p1_types
            assert "header_footer_footnote" in p1_types

            p2_types = {r.region_type for r in doc_prof.pages[1].canonical_objects}
            assert "borderless_shaded_table" in p2_types

            resolved = router._resolve_profiles(pdf_bytes, profiles=None, source_id=source_id, conn=conn)
            assert len(resolved) == 2
            assert {r.region_type for r in resolved[0].canonical_objects} == p1_types
            assert {r.region_type for r in resolved[1].canonical_objects} == p2_types
        finally:
            if source_id is not None:
                conn.execute("DELETE FROM sources WHERE source_id = %s", (str(source_id),))
                conn.commit()


def test_strip_level_completeness_garble_and_tier1_strip_recovery(tmp_path: Path) -> None:
    """Verify uncovered horizontal text strips & garble outliers trigger and recover via Tier 1 strip OCR."""
    from PIL import ImageFont
    from src.extraction.extractors.docling_ext import DoclingLocalExtractor

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )

    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except Exception:
        font = ImageFont.load_default()

    # Build a 3-line prose image where line 1 & line 3 are large enough to dominate ink (>70% when covered),
    # while line 2 is missed and a garbled outlier unit is present.
    img = Image.new("RGB", (1400, 700), "white")
    draw = ImageDraw.Draw(img)
    draw.text((80, 90), "Equitable Life Payments Scheme eligibility rules.", fill="black", font=font)
    draw.text((80, 240), "31 December 2000 committed 1500 million payments.", fill="black", font=font)
    draw.text((80, 390), "The scheme closed to new entrants in December.", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    partial_res = PageExtractionResult(
        physical_page_num=1,
        extractor="docling_fast",
        extractor_version="docling-fast-test",
        units=[
            ExtractedUnit(
                unit_type="text",
                content_text="Equitable Life Payments Scheme eligibility rules.",
                bbox_json=BBox(x0=75, y0=85, x1=920, y1=135, coord_space="image_px", width=1400, height=700),
                confidence=0.98,
                extractor="docling_fast",
            ),
            ExtractedUnit(
                unit_type="text",
                content_text="() ()())",
                bbox_json=BBox(x0=75, y0=235, x1=220, y1=285, coord_space="image_px", width=1400, height=700),
                confidence=0.66,
                extractor="docling_fast",
            ),
            ExtractedUnit(
                unit_type="text",
                content_text="The scheme closed to new entrants in December.",
                bbox_json=BBox(x0=75, y0=385, x1=920, y1=435, coord_space="image_px", width=1400, height=700),
                confidence=0.98,
                extractor="docling_fast",
            ),
        ],
        tables=[],
        mean_confidence=0.975,
    )

    rep = evaluate_page_completeness(partial_res, png_bytes, settings=settings)
    assert rep.needs_escalation is True
    assert "uncovered_text_strip" in rep.reasons
    assert "unit_low_conf_or_garble" in rep.reasons
    assert rep.garbled_unit_count == 1
    assert rep.low_conf_outlier_count == 1
    assert len(rep.uncovered_text_strips) >= 1

    ext = DoclingLocalExtractor(settings=settings)
    recovered = ext.recover_uncovered_text_strips(
        png_bytes,
        partial_res,
        rep.uncovered_text_strips,
        rep.unit_outlier_bboxes,
    )
    assert "strip_ocr" in recovered.extractor
    rec_text = " ".join(u.content_text for u in recovered.units)
    assert "2000" in rec_text or "1500" in rec_text or "December" in rec_text
    rep_after = evaluate_page_completeness(recovered, png_bytes, settings=settings)
    assert rep_after.uncovered_text_strips == []
    assert rep_after.garbled_unit_count == 0
    assert rep_after.passed is True


def test_borderless_table_guard_prevents_multicolumn_collapse_and_escalates(tmp_path: Path) -> None:
    """2-col label+prose shaded tables assemble locally; >=3-col numeric tables refuse 2-col collapse and escalate."""
    import numpy as np
    import cv2
    from src.extraction.extractors.docling_ext import DoclingLocalExtractor

    img = Image.new("RGB", (1200, 1400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 220, 1120, 224], fill="black")
    draw.rectangle([80, 520, 1120, 524], fill="black")
    draw.rectangle([80, 260, 1120, 340], fill=(232, 232, 236))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    gray = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)

    # 1. True 2-column label + prose shaded layout -> builds clean 2x2 table
    prose_2col_items = [
        (100.0, 260.0, 260.0, 300.0, "Equitable Life", 0.99),
        (100.0, 310.0, 260.0, 345.0, "Scheme (ELPS)", 0.99),
        (360.0, 260.0, 1080.0, 300.0, "The scheme compensates eligible policyholders from 1992 to 2000.", 0.98),
        (100.0, 400.0, 240.0, 440.0, "Oil and gas", 0.99),
        (360.0, 400.0, 1080.0, 440.0, "Decommissioning Relief Deeds cover North Sea field claims.", 0.98),
    ]
    tbls_2col, _, unparsed_2col = DoclingLocalExtractor._extract_borderless_shaded_tables(
        gray, prose_2col_items, 1200, 1400, extractor_name="docling_table"
    )
    assert unparsed_2col is False
    assert len(tbls_2col) == 1
    assert tbls_2col[0].col_count == 2
    assert tbls_2col[0].row_count == 2

    # 2. Multi-column (8-col) numeric financial statement table -> refuses 2-col collapse & escalates
    fin_8col_items = [
        (100.0, 260.0, 250.0, 295.0, "Balances at 1 April", 0.98),
        (420.0, 260.0, 500.0, 295.0, "10,554", 0.98),
        (560.0, 260.0, 620.0, 295.0, "171", 0.98),
        (680.0, 260.0, 740.0, 295.0, "227", 0.98),
        (800.0, 260.0, 880.0, 295.0, "11,734", 0.98),
        (100.0, 340.0, 260.0, 375.0, "Provided in year", 0.98),
        (420.0, 340.0, 500.0, 375.0, "596", 0.98),
        (560.0, 340.0, 620.0, 375.0, "181", 0.98),
        (680.0, 340.0, 740.0, 375.0, "8", 0.98),
        (800.0, 340.0, 880.0, 375.0, "785", 0.98),
    ]
    tbls_multi, _, unparsed_multi = DoclingLocalExtractor._extract_borderless_shaded_tables(
        gray, fin_8col_items, 1200, 1400, extractor_name="docling_table"
    )
    assert unparsed_multi is True
    assert tbls_multi == []

    # Completeness must flag unparsed_multicolumn_borderless_table for Azure/VLM escalation
    res_multi = PageExtractionResult(
        physical_page_num=1,
        extractor="docling_table",
        extractor_version="docling-table-test",
        units=[
            ExtractedUnit(
                unit_type="text",
                content_text=it[4],
                bbox_json=BBox(x0=it[0], y0=it[1], x1=it[2], y1=it[3], coord_space="image_px", width=1200, height=1400),
                confidence=it[5],
                extractor="docling_table",
            )
            for it in fin_8col_items
        ],
        tables=[],
        mean_confidence=0.98,
        raw_metadata={"unparsed_multicolumn_table": True},
    )
    rep = evaluate_page_completeness(res_multi, png_bytes, settings=Settings(local_only=True, data_dir=tmp_path))
    assert rep.needs_escalation is True
    assert "table_anomaly" in rep.reasons
    assert "unparsed_multicolumn_borderless_table" in rep.table_anomalies


def test_detect_shifted_or_empty_column_and_note_exclusion() -> None:
    """Spanning-header shifts / blank trailing columns flag anomaly; interior blank Note columns do not."""
    from src.extraction.completeness import detect_table_or_chart_anomalies

    # 1. Trailing column 100% blank (e.g., missed rightmost timeline / date column)
    trailing_blank = ExtractedTable(
        table_title="Summary Schedule",
        flattened_headers=["Article", "Area", "2024-25", "2023-24", "Expected time period"],
        rows_json=[
            ["136", "Receivables", "106", "1,301", ""],
            ["136", "Payables", "(99)", "(58)", ""],
        ],
        row_count=2,
        col_count=5,
    )
    anoms_trailing = detect_table_or_chart_anomalies([trailing_blank], [])
    assert any(a.startswith("shifted_or_empty_column:") for a in anoms_trailing)

    # 2. Shifted column with auto-generated col_N header
    shifted_auto_col = ExtractedTable(
        flattened_headers=["Line", "2024-25 Plan", "Assets", "Liabilities", "col_5"],
        rows_json=[
            ["Total", "", "120", "(80)", "(40)"],
            ["Net", "", "120", "(80)", "(40)"],
        ],
        row_count=2,
        col_count=5,
    )
    anoms_shifted = detect_table_or_chart_anomalies([shifted_auto_col], [])
    assert any(a.startswith("shifted_or_empty_column:") for a in anoms_shifted)

    # 3. Valid interior Note column left blank must NOT falsely trigger anomaly
    valid_blank_note = ExtractedTable(
        flattened_headers=["Account", "Note", "2024-25", "2023-24"],
        rows_json=[
            ["Cash and deposits", "", "450", "410"],
            ["Accruals", "", "(120)", "(95)"],
        ],
        row_count=2,
        col_count=4,
    )
    anoms_note = detect_table_or_chart_anomalies([valid_blank_note], [])
    assert not any(a.startswith("shifted_or_empty_column:") for a in anoms_note)


def test_reconcile_colored_matrix_tables_recovers_gantt_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenCV HSV + ruled-grid detection recovers exact colored bar spans and populates empty timeline columns."""
    from src.extraction.extractors import colored_matrix

    # Build a crisp 1400x700 PNG with left label cols + 6 narrow timeline cols + 2 bars + 2 legend swatches
    img = Image.new("RGB", (1400, 700), "white")
    draw = ImageDraw.Draw(img)

    # Vertical grid lines: col0=[40..280], col1=[280..520], narrow timeline cols 520..1240 (120px each, 6 cols)
    v_xs = [40, 280, 520, 640, 760, 880, 1000, 1120, 1240]
    h_ys = [40, 100, 260, 320, 380, 490]

    # Top spanning header row (y=40..100): left cols have vertical lines, timeline cols do NOT span y=40..100
    for x in v_xs[:3] + [v_xs[-1]]:
        draw.line([(x, h_ys[0]), (x, h_ys[-1])], fill="black", width=2)
    # Sub-column vertical lines start at h_ys[1]=100 down to h_ys[-1]=490
    for x in v_xs[3:-1]:
        draw.line([(x, h_ys[1]), (x, h_ys[-1])], fill="black", width=2)
    # Horizontal grid lines across full width
    for y in h_ys:
        draw.line([(v_xs[0], y), (v_xs[-1], y)], fill="black", width=2)

    # Bar 1 (y=263..317): FVtPL asset (salmon/peach RGB) spanning cols 2025..2028 (x=523..997)
    draw.rectangle([523, 263, 997, 317], fill=(240, 200, 186))
    # Bar 2 (y=323..377): FVtPL liability (yellow/gold RGB) spanning cols 2025..2026 (x=523..757)
    draw.rectangle([523, 323, 757, 377], fill=(251, 212, 112))

    # Legend swatches in row y=380..490 + dark text strokes to the right of each swatch
    draw.rectangle([535, 415, 625, 455], fill=(240, 200, 186))
    draw.rectangle([635, 425, 745, 445], fill="black")
    draw.rectangle([895, 415, 985, 455], fill=(251, 212, 112))
    draw.rectangle([995, 425, 1105, 445], fill="black")

    # Add simple text-like horizontal strokes inside header band (y=115..245) without exceeding vertical line height
    for cx in v_xs[2:-1]:
        draw.rectangle([cx + 45, 165, cx + 85, 185], fill="black")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    years = iter(["2025", "2026", "2027", "2028", "2029", "2030"])
    legend_labels = iter(["FVtPL asset", "FVtPL liability"])

    def _fake_ocr(_ocr_obj, crop, *, rotate_vertical: bool = False) -> str:
        if rotate_vertical:
            return next(years, "2031")
        # Legend crops have height ~36 (from 40px swatch) vs bar row height ~54 (from 60px bar row)
        if crop.shape[0] < 45:
            return next(legend_labels, "Legend")
        return "row_cell"

    monkeypatch.setattr(colored_matrix, "_get_rapidocr", lambda: object())
    monkeypatch.setattr(colored_matrix, "_ocr_crop", _fake_ocr)

    raw_res = PageExtractionResult(
        physical_page_num=183,
        extractor="vision_llm",
        extractor_version="v1",
        tables=[
            ExtractedTable(
                table_title="EU Financial Settlement – Summary",
                flattened_headers=["Article", "SoFP Area", "2024-25", "Expected time period"],
                rows_json=[
                    ["136", "Receivables", "106", ""],
                    ["136", "Payables", "(99)", ""],
                    ["", "Total", "7", ""],
                ],
                row_count=3,
                col_count=4,
                extractor="vision_llm",
            ),
            ExtractedTable(
                table_title="Expected time period",
                flattened_headers=["x_axis", "series_name", "value"],
                rows_json=[
                    ["2026", "FVtPL asset", "136 Receivables"],
                    ["2027", "FVtPL liability", "136 Payables"],
                ],
                row_count=2,
                col_count=3,
                extractor="vision_llm",
            ),
        ],
    )

    reconciled = colored_matrix.reconcile_colored_matrix_tables(png_bytes, raw_res)
    primary = reconciled.tables[0]
    chart = reconciled.tables[1]

    assert primary.rows_json[0][3] == "2025-2028 (FVtPL asset)"
    assert primary.rows_json[1][3] == "2025-2026 (FVtPL liability)"
    assert primary.rows_json[2][3] == ""
    assert chart.flattened_headers == ["category", "series_name", "value"]
    assert chart.rows_json == [
        ["136 - Receivables", "FVtPL asset", "2025-2028"],
        ["136 - Payables", "FVtPL liability", "2025-2026"],
    ]

    # Case B: Expanded per-year columns in primary table collapse cleanly into 1 reconciled timeline column
    years_b = iter(["2025", "2026", "2027", "2028", "2029", "2030"])
    legend_b = iter(["FVtPL asset", "FVtPL liability"])

    def _fake_ocr_b(_ocr_obj, crop, *, rotate_vertical: bool = False) -> str:
        if rotate_vertical:
            return next(years_b, "2031")
        if crop.shape[0] < 45:
            return next(legend_b, "Legend")
        return "row_cell"

    monkeypatch.setattr(colored_matrix, "_ocr_crop", _fake_ocr_b)
    expanded_res = PageExtractionResult(
        physical_page_num=183,
        extractor="vision_llm",
        extractor_version="v1",
        tables=[
            ExtractedTable(
                table_title="EU Financial Settlement – Summary",
                flattened_headers=[
                    "Article",
                    "SoFP Area",
                    "2024-25",
                    "Expected time period 2025",
                    "Expected time period 2026",
                    "Expected time period 2027",
                    "Expected time period 2028",
                    "Expected time period 2029",
                    "Expected time period 2030",
                ],
                rows_json=[
                    ["136", "Receivables", "106", "FVtPL asset", "", "FVtPL asset", "", "", ""],
                    ["136", "Payables", "(99)", "", "FVtPL liability", "", "", "", ""],
                    ["", "Total", "7", "", "", "", "", "", ""],
                ],
                row_count=3,
                col_count=9,
                extractor="vision_llm",
            )
        ],
    )
    reconciled_b = colored_matrix.reconcile_colored_matrix_tables(png_bytes, expanded_res)
    assert len(reconciled_b.tables) == 2
    assert reconciled_b.tables[0].flattened_headers == [
        "Article",
        "SoFP Area",
        "2024-25",
        "Expected time period",
    ]
    assert reconciled_b.tables[0].rows_json[0][3] == "2025-2028 (FVtPL asset)"
    assert reconciled_b.tables[0].rows_json[1][3] == "2025-2026 (FVtPL liability)"
    assert reconciled_b.tables[1].rows_json == [
        ["136 - Receivables", "FVtPL asset", "2025-2028"],
        ["136 - Payables", "FVtPL liability", "2025-2026"],
    ]

    # Case B2: Expanded bare-year columns (without prefix) also collapse cleanly
    years_b2 = iter(["2025", "2026", "2027", "2028", "2029", "2030"])
    legend_b2 = iter(["FVtPL asset", "FVtPL liability"])
    monkeypatch.setattr(
        colored_matrix,
        "_ocr_crop",
        lambda _o, c, *, rotate_vertical=False: (
            next(years_b2, "2031") if rotate_vertical else (next(legend_b2, "Legend") if c.shape[0] < 45 else "row")
        ),
    )
    bare_expanded_res = PageExtractionResult(
        physical_page_num=183,
        extractor="vision_llm",
        extractor_version="v1",
        tables=[
            ExtractedTable(
                table_title="Expected time period for receipt/payment",
                flattened_headers=["category", "series_name", "value"],
                rows_json=[["dummy", "FVtPL asset", "2025"]],
                row_count=1,
                col_count=3,
                extractor="vision_llm",
            ),
            ExtractedTable(
                table_title="EU Financial Settlement – Summary",
                flattened_headers=["Article", "SoFP Area", "2024-25", "2025", "2026", "2027", "2028", "2029", "2030"],
                rows_json=[
                    ["136", "Receivables", "106", "FVtPL asset", "", "", "", "", ""],
                    ["136", "Provision", "(99)", "FVtPL liability", "", "", "", "", ""],
                    ["", "Total", "7", "", "", "", "", "", ""],
                ],
                row_count=3,
                col_count=9,
                extractor="vision_llm",
            ),
        ],
    )
    reconciled_b2 = colored_matrix.reconcile_colored_matrix_tables(png_bytes, bare_expanded_res)
    assert len(reconciled_b2.tables) == 2
    assert reconciled_b2.tables[0].flattened_headers == [
        "Article",
        "SoFP Area",
        "2024-25",
        "Expected time period for receipt/payment",
    ]
    assert reconciled_b2.tables[0].rows_json[0][2] == "106"
    assert reconciled_b2.tables[0].rows_json[1][2] == "(99)"
    assert reconciled_b2.tables[0].rows_json[1][3] == "2025-2026 (FVtPL liability)"
    assert reconciled_b2.tables[1].rows_json[1] == ["136 - Provision", "FVtPL liability", "2025-2026"]




def test_ollama_vision_request_sets_context_and_output_limits(tmp_path: Path) -> None:
    """Dense pages were cut off mid-JSON under Ollama's default context; the request must carry explicit limits."""
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        content = json.dumps({"page_type": "text", "units": [{"unit_type": "text", "content_text": "Hello"}]})
        return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    settings = Settings(local_only=True, data_dir=tmp_path, ollama_num_ctx=12000, ollama_num_predict=3000)
    ext = VisionLLMExtractor(settings=settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    try:
        ext.extract_page_png(buf.getvalue(), physical_page_num=1, img_width=64, img_height=64)
    except Exception:
        pass  # only the outgoing request matters here
    assert sent["options"] == {"temperature": 0.0, "num_ctx": 12000, "num_predict": 3000}


def _ollama_png_height(request: httpx.Request) -> tuple[dict, int]:
    import base64

    import cv2
    import numpy as np

    body = json.loads(request.content)
    raw = base64.b64decode(body["messages"][0]["images"][0])
    return body, cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape[0]


def test_ollama_dense_page_cut_off_is_split_into_strips(tmp_path: Path) -> None:
    """Output cut off on the full page -> retry (same limits, compact hint) -> split at a blank row -> merged, bboxes remapped."""
    calls: list[tuple[int, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body, h = _ollama_png_height(request)
        calls.append((h, body["options"]["num_ctx"]))
        if h > 300:  # "dense" full page: model hits the length limit mid-JSON
            return httpx.Response(200, json={"message": {"content": '{"units": [{"content_text": "Tot'}, "done_reason": "length"})
        content = json.dumps({"units": [{"content_text": f"strip h={h}", "bbox_norm": [0.0, 0.0, 1.0, 1.0]}]})
        return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    img = Image.new("RGB", (100, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in list(range(10, 150, 12)) + list(range(250, 390, 12)):  # text lines, blank band 150..250
        draw.rectangle([5, y, 95, y + 6], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    settings = Settings(local_only=True, data_dir=tmp_path, ollama_num_ctx=4000, ollama_num_predict=1000)
    ext = VisionLLMExtractor(settings=settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = ext.extract_page_png(buf.getvalue(), physical_page_num=7, img_width=100, img_height=400)

    assert calls[:2] == [(400, 4000), (400, 4000)]  # retry stays within the configured ceiling
    assert len(calls) == 4 and all(h < 300 for h, _ in calls[2:])
    assert res.extractor.endswith("_split") and len(res.units) == 2
    cut = res.raw_metadata["split_rows"][0]
    assert 150 <= cut <= 250  # split inside the blank band, not through a text line
    top, bottom = (u.bbox_json for u in res.units)
    assert (top.y0, top.y1) == (0.0, float(cut)) and (bottom.y0, bottom.y1) == (float(cut), 400.0)
    assert top.coord_space == "image_px" and bottom.height == 400.0


def test_ollama_falls_back_to_next_model(tmp_path: Path) -> None:
    """A model that errors on a page is replaced by the next OLLAMA_VISION_FALLBACK_MODELS entry."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body, _ = _ollama_png_height(request)
        seen.append(body["model"])
        if body["model"] == "primary-vl":
            return httpx.Response(500, text="model crashed")
        content = json.dumps({"units": [{"content_text": "Total 42"}]})
        return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    settings = Settings(
        local_only=True, data_dir=tmp_path, ollama_vision_model="primary-vl",
        ollama_vision_fallback_models="primary-vl, backup-vl",
    )
    ext = VisionLLMExtractor(settings=settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    res = ext.extract_page_png(buf.getvalue(), physical_page_num=1, img_width=64, img_height=64)

    assert seen == ["primary-vl", "primary-vl", "backup-vl"]
    assert "backup-vl" in res.extractor_version and res.units[0].content_text == "Total 42"


def test_rapidocr_keeps_word_spaces_on_300dpi_pages() -> None:
    """RapidOCR shrinks pages to max_side_len (default 2000 px) before cropping lines; at 300 dpi that blurs the
    word gaps and lines come back as 'workedinclosecoordinationwith'. The app's OCR must run at full resolution."""
    import numpy as np

    from src.extraction.extractors import docling_ext

    docling_ext._OCR_THREAD_LOCAL.__dict__.pop("instance", None)
    ocr = docling_ext._get_rapidocr()
    lines = ["worked in close coordination with", "conditions, we have continued to deliver"]
    font = ImageFont.truetype("arial.ttf", 30)
    img = Image.new("RGB", (2550, 3300), "white")  # US letter at 300 dpi
    draw = ImageDraw.Draw(img)
    for i, text in enumerate(lines * 3):
        draw.text((330 + (i % 2) * 980, 300 + 52 * i), text, fill="black", font=font)
    res, _ = ocr(np.asarray(img))
    texts = [r[1].strip() for r in res]
    assert len(texts) == 6
    assert all(t in lines for t in texts), texts


def test_gemini_vision_boxes_use_gemini_native_order(tmp_path: Path) -> None:
    """Gemini is trained on [ymin, xmin, ymax, xmax] (0..1000) and drifted into it mid-page when asked for
    [x0,y0,x1,y1] (Financial.pdf p200: every box after the 3rd sat at y0=130, the left margin). Ask for the
    native order and convert, so stored boxes are always x-first."""
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["prompt"] = json.loads(request.content)["contents"][0]["parts"][0]["text"]
        page = {"units": [{"unit_type": "heading", "content_text": "Credit risk - Pool Re", "bbox_norm": [500, 130, 515, 330]}],
                "tables": [{"table_title": None, "flattened_headers": ["In m", "2025"], "rows": [["Cash", "42"]],
                            "detected_unit": None, "bbox_norm": [600, 120, 700, 880]}], "confidence": 0.95}
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(page)}]}}],
                                         "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10}})

    settings = Settings(local_only=False, gemini_api_key="fake-key", data_dir=tmp_path, extraction_cache_dir=tmp_path / "cache")
    ext = VisionLLMExtractor(settings=settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(buf, format="PNG")
    res = ext.extract_page_png(buf.getvalue(), physical_page_num=200, img_width=100, img_height=100)

    assert "[ymin,xmin,ymax,xmax]" in sent["prompt"] and "[x0,y0,x1,y1]" not in sent["prompt"]
    head, table = res.units[0].bbox_json, res.tables[0].bbox_json
    assert (head.x0, head.y0, head.x1, head.y1) == (130.0, 500.0, 330.0, 515.0)
    assert (table.x0, table.y0, table.x1, table.y1) == (120.0, 600.0, 880.0, 700.0)
    ollama_fp = VisionLLMExtractor(settings=Settings(local_only=True, data_dir=tmp_path)).cache_fingerprint()
    assert ext.cache_fingerprint() != ollama_fp  # old x-first Gemini cache entries must not be reused


def _page_canvas() -> "np.ndarray":
    import numpy as np

    return np.full((1100, 850), 255, np.uint8)


def test_box_diagram_detected_only_for_separated_boxes_joined_by_lines() -> None:
    import cv2

    from src.extraction.completeness import detect_box_diagram

    # org chart: a root box, two children, two grandchildren, joined by elbow connectors; one box filled
    diagram = _page_canvas()
    boxes = [(325, 150, 525, 210), (150, 300, 350, 360), (500, 300, 700, 360), (80, 450, 260, 510), (280, 450, 460, 510)]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(diagram, (x0, y0), (x1, y1), 0, -1 if i == 2 else 3)
    for (px, py), kids in {(425, 210): [(250, 300), (600, 300)], (250, 360): [(170, 450), (370, 450)]}.items():
        mid = py + 40
        cv2.line(diagram, (px, py), (px, mid), 0, 2)
        for kx, ky in kids:
            cv2.line(diagram, (px, mid), (kx, mid), 0, 2)
            cv2.line(diagram, (kx, mid), (kx, ky), 0, 2)
    assert detect_box_diagram(diagram)

    # ruled table: adjacent cells sharing borders is not a diagram
    table = _page_canvas()
    for r in range(8):
        for c in range(4):
            cv2.rectangle(table, (100 + c * 160, 200 + r * 60), (260 + c * 160, 260 + r * 60), 0, 2)
    assert not detect_box_diagram(table)

    # the same boxes without connecting lines is not a diagram
    loose = _page_canvas()
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(loose, (x0, y0), (x1, y1), 0, 3)
    assert not detect_box_diagram(loose)

    # scale independent: a 300-DPI-sized render of the diagram is still detected
    assert detect_box_diagram(cv2.resize(diagram, (2550, 3300), interpolation=cv2.INTER_NEAREST))


def _period_page(table_headers: list[str], figure_text: str):
    from src.extraction.extractors.base import ExtractedTable, ExtractedUnit

    units = [
        ExtractedUnit(unit_type="figure", content_text=figure_text, extractor="vision_llm"),
        ExtractedUnit(unit_type="text", content_text="HM Treasury Annual Report & Accounts 2024–25", extractor="vision_llm"),
    ]
    rows = [["Core"] + ["1,000"] * (len(table_headers) - 1)]
    tables = [
        ExtractedTable(
            table_title="SOPS4.1 Income", flattened_headers=table_headers, rows_json=rows,
            row_count=1, col_count=len(table_headers), extractor="vision_llm",
        )
    ]
    return units, tables


def test_page_period_labels_applied_only_when_page_prints_one_other_period() -> None:
    from src.extraction.extractors.base import ExtractedUnit
    from src.extraction.extractors.vision_llm import apply_page_period_labels

    figure = "Figure 14\n- HM Treasury -> £354m (£252m 2023-24)"
    headers = ["Item", "Note", "Outturn", "Estimate", "Prior Year 2023-24"]
    src = "HM Treasury Annual Report & Accounts 2024–25"

    units, tables = _period_page(headers, figure)
    tables[0].rows_json = [["Core", "4", "1,000", "900", "800"]]
    apply_page_period_labels(units, tables)
    t = tables[0]
    assert t.flattened_headers == [
        "Item", "Note", "Outturn [2024–25, period from page]", "Estimate [2024–25, period from page]",
        "Prior Year 2023-24",
    ]
    assert f"Period source: {src}" in (t.table_title or "")
    assert "Outturn [2024–25, period from page]" in t.markdown_text
    fig_lines = units[0].content_text.splitlines()
    assert fig_lines[0] == "Figure 14"
    assert fig_lines[1] == f"Values without a period are for 2024–25 [period from page: {src}]"

    # refused: the page prints two candidate periods, or none besides the comparative
    units, tables = _period_page(headers, figure)
    units.append(ExtractedUnit(unit_type="text", content_text="Spending plans for 2025-26", extractor="vision_llm"))
    apply_page_period_labels(units, tables)
    assert tables[0].flattened_headers == headers and units[0].content_text == figure
    units, tables = _period_page(headers, figure)
    units[1].content_text = "HM Treasury Annual Report & Accounts"
    apply_page_period_labels(units, tables)
    assert tables[0].flattened_headers == headers and units[0].content_text == figure

    # nothing to label: no comparative period at all
    units, tables = _period_page(["Item", "A", "B", "C"], "Figure 1\n- A: £5m")
    apply_page_period_labels(units, tables)
    assert tables[0].flattened_headers == ["Item", "A", "B", "C"] and units[0].content_text == "Figure 1\n- A: £5m"


def test_figure_period_line_repeats_in_every_split_figure_chunk() -> None:
    from src.indexing.chunker import split_figure_text

    text = "Figure 14\nValues without a period are for 2024-25 [period from page: Report 2024–25]\n" + "\n".join(
        f"- Regulator {i} -> HM Treasury £{i}m (£{i}m 2023-24)" for i in range(120)
    )
    pieces = split_figure_text(text, max_tokens=420, overlap_tokens=20, prefix="[Figure]\n", model_name="BAAI/bge-base-en-v1.5")
    assert len(pieces) >= 2
    assert all("Values without a period are for 2024-25" in p for p in pieces)


def test_chart_tables_with_estimated_values_get_a_title_note() -> None:
    from src.extraction.extractors.base import ExtractedTable
    from src.extraction.extractors.vision_llm import apply_chart_estimate_notes

    def chart(rows: list[list[str]]) -> ExtractedTable:
        return ExtractedTable(table_title="Figure 1: History of balance sheet £m", flattened_headers=["x_axis", "series_name", "value"],
                              rows_json=rows, row_count=len(rows), col_count=3, extractor="vision_llm")

    read_off_scale = chart([["2023-24", "Assets", "~25000"], ["2024-25", "Assets", "~ 25,000"]])
    printed = chart([["2023-24", "Assets", "30.2"], ["2024-25", "Assets", "28.9"]])
    apply_chart_estimate_notes([read_off_scale, printed])
    assert read_off_scale.table_title.endswith("(values marked ~ are read off the chart's scale, not printed)")
    assert printed.table_title == "Figure 1: History of balance sheet £m"


def test_table_text_loss_counts_ocr_text_inside_a_table_box_missing_from_its_cells() -> None:
    from src.extraction.extractors.base import BBox, ExtractedTable
    from src.extraction.extractors.docling_ext import table_text_loss

    box = BBox(x0=100, y0=100, x1=1000, y1=600, coord_space="image_px", width=2000, height=3000)
    table = ExtractedTable(table_title=None, flattened_headers=["Detail", "Performance"],
                           rows_json=[["Scrutiny by Public", "HM Treasury replied to 6,373 enquiries"]],
                           row_count=1, col_count=2, extractor="docling_table")
    ocr = [
        (110, 110, 300, 130, "Detail", 0.99),
        (110, 150, 300, 170, "Scrutiny by Public", 0.99),
        (110, 190, 400, 210, "Treasury ministers and officials are committed", 0.99),  # in the box, in no cell
        (500, 150, 990, 170, "HM Treasury replied to 6,373 enquiries", 0.99),
        (110, 900, 500, 920, "Body text below the table", 0.99),  # outside the box: ignored
    ]
    loss = table_text_loss([table], [box], ocr)
    assert 0.35 < loss < 0.45
    assert table_text_loss([table], [box], ocr[:2] + ocr[3:]) == 0.0


def test_table_whose_first_column_is_a_chart_axis_scale_is_an_anomaly() -> None:
    from src.extraction.completeness import detect_table_or_chart_anomalies
    from src.extraction.extractors.base import ExtractedTable

    def tbl(headers: list[str], first_col: list[str]) -> ExtractedTable:
        rows = [[v, "x"] for v in first_col]
        return ExtractedTable(table_title=None, flattened_headers=headers, rows_json=rows, row_count=len(rows),
                              col_count=2, extractor="docling_table")

    # OCR of a line chart: y-axis ticks down the first column, "0" tick dropped / a minus sign lost
    fig7 = tbl(["140", "132"], ["120", "100", "80", "60", "40", "20", "-20", ""])
    fig8 = tbl(["8", ""], ["6", "4", "2", "O", "2", "-4", "-6", "-8", "-10", ""])
    years = tbl(["Year", "Value"], ["2020", "2021", "2022", "2023", "2024"])
    notes = tbl(["Note", "Amount"], ["1", "2", "3", "4", "5"])  # row numbers step +1: not an axis
    money = tbl(["Item", "£m"], ["1,200", "35", "(48)", "410", "7"])
    assert any("chart_axis_table" in a for a in detect_table_or_chart_anomalies([fig7], []))
    assert any("chart_axis_table" in a for a in detect_table_or_chart_anomalies([fig8], []))
    for t in (years, notes, money):
        assert not any("chart_axis_table" in a for a in detect_table_or_chart_anomalies([t], []))


def test_ocr_digit_letter_misreads_are_found_in_units_and_table_cells() -> None:
    from src.extraction.completeness import find_ocr_misreads
    from src.extraction.extractors.base import ExtractedTable

    def unit(text: str) -> ExtractedUnit:
        return ExtractedUnit(unit_type="text", content_text=text, confidence=0.99, extractor="docling_table")

    misread = [unit("scheduled to be c0mpleted in 2025-26"), unit("net zero by 2o5o and the l0-Year Strategy"),
               unit("Year to the 3l March 2025")]
    table = ExtractedTable(table_title=None, flattened_headers=["Item", "Note"], rows_json=[["Pool Re income", "5o%"]],
                           row_count=1, col_count=2, extractor="docling_table")
    clean = [unit("Year to the 31 March 2025, HC 1244, SW1W 9SP, Article 143, 10-Year Strategy, 50%"),
             unit("See https://assets.net/nc7h1cs4q6ic/2p6wlkGW and ca805eb25a23a08e0a"),
             unit("Integrity, Open, IFRS 9, Level 1 and Level 2, CO2 emissions, B2B")]
    assert find_ocr_misreads(misread, []) == ["c0m", "2o5o", "l0", "3l"]
    assert find_ocr_misreads([], [table]) == ["5o"]
    assert find_ocr_misreads(clean, []) == []


def test_ocr_misreads_send_an_ocr_page_to_escalation_but_not_a_vision_page() -> None:
    img = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(img).rectangle([40, 40, 360, 60], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    box = BBox(x0=40, y0=40, x1=360, y1=60, coord_space="image_px", width=400, height=400)

    def page(extractor: str) -> PageExtractionResult:
        u = ExtractedUnit(unit_type="text", content_text="Delivery of Spending Review 2o25, with investment in adaptation",
                          bbox_json=box, confidence=0.99, extractor=extractor)
        return PageExtractionResult(physical_page_num=1, extractor=extractor, extractor_version="t", units=[u],
                                    mean_confidence=0.99)

    rep = evaluate_page_completeness(page("docling_table"), buf.getvalue())
    assert rep.needs_escalation and "ocr_misreads:1" in rep.reasons
    assert not any(r.startswith("ocr_misreads") for r in evaluate_page_completeness(page("vision_llm"), buf.getvalue()).reasons)


def test_ocr_misread_text_fix_corrects_numbers_and_words_but_leaves_codes() -> None:
    from src.extraction.completeness import fix_ocr_misreads

    fixed = {
        "Year to the 3l March 2025": "Year to the 31 March 2025",
        "net zero by 2o5o": "net zero by 2050",
        "the cross-cutting l0-Year Infrastructure Strategy": "the cross-cutting 10-Year Infrastructure Strategy",
        "Accounts Act 2ooo.": "Accounts Act 2000.",
        "Under Article l43, see page ll8.": "Under Article 143, see page 118.",
        "a 5o% increase in 2O24": "a 50% increase in 2024",
        "scheduled to be c0mpleted": "scheduled to be completed",
        "liability to rep0rt; Direct0r": "liability to report; Director",
    }
    for raw, want in fixed.items():
        assert fix_ocr_misreads(raw) == want
    untouched = [
        "HC 1244, SW1W 9SP, CO2, B2B, IFRS 9, Level 1, ISA 500, Il", "https://x.net/nc7h1cs4q6ic/2p6wlkGW",
        "ref ca805eb25a23a08e0a", "email foo1bar@x.org", "Integrity and Open", "Q1 2025, Q4", "2i Anglian",
    ]
    for raw in untouched:
        assert fix_ocr_misreads(raw) == raw


def test_router_fixes_ocr_misreads_before_the_completeness_check() -> None:
    from src.extraction.completeness import find_ocr_misreads
    from src.extraction.extractors.base import ExtractedTable
    from src.extraction.router import fix_result_ocr_misreads

    u = ExtractedUnit(unit_type="text", content_text="Delivery of Spending Review 2o25 by 3l March", confidence=0.99,
                      extractor="docling_table")
    t = ExtractedTable(table_title="Movements in 2O24", flattened_headers=["Item", "2o25"], rows_json=[["Share", "5o%"]],
                       markdown_text="| Item | 2o25 |\n| --- | --- |\n| Share | 5o% |", row_count=1, col_count=2,
                       extractor="docling_table")
    res = PageExtractionResult(physical_page_num=1, extractor="docling_table", extractor_version="t", units=[u], tables=[t])
    out = fix_result_ocr_misreads(res)
    assert out.units[0].content_text == "Delivery of Spending Review 2025 by 31 March"
    assert out.tables[0].table_title == "Movements in 2024" and out.tables[0].flattened_headers == ["Item", "2025"]
    assert out.tables[0].rows_json == [["Share", "50%"]] and "5o%" not in out.tables[0].markdown_text
    assert out.raw_metadata["ocr_misreads_fixed"] == 5 and find_ocr_misreads(out.units, out.tables) == []
    assert res.units[0].content_text.endswith("3l March")  # cached result is not mutated


def test_ocr_lines_fill_areas_a_vision_read_left_out() -> None:
    from src.extraction.extractors.base import ExtractedTable
    from src.extraction.router import fill_vision_gaps_from_ocr

    def box(x0: int, y0: int, x1: int, y1: int) -> BBox:
        return BBox(x0=x0, y0=y0, x1=x1, y1=y1, coord_space="image_px", width=1000, height=1000)

    def unit(text: str, b: BBox, ex: str, utype: str = "text", conf: float = 0.9) -> ExtractedUnit:
        return ExtractedUnit(unit_type=utype, content_text=text, bbox_json=b, confidence=conf, extractor=ex)

    chart = ExtractedTable(table_title="Aged bands 5 year trend", flattened_headers=["x_axis", "series_name", "value"],
                           rows_json=[["31-Mar-21", "Under 30", "49.4%"]], row_count=1, col_count=3,
                           bbox_json=box(500, 100, 950, 450), extractor="vision_llm")
    vlm = PageExtractionResult(physical_page_num=1, extractor="vision_llm", extractor_version="g", tables=[chart],
                               units=[unit("Age Bands", box(50, 50, 400, 80), "vision_llm", "heading")])
    ocr = PageExtractionResult(physical_page_num=1, extractor="docling_table", extractor_version="d", units=[
        unit("Age Bands", box(52, 50, 398, 80), "docling_table"),       # covered by the vision heading
        unit("49.4%", box(600, 300, 660, 320), "docling_table"),        # inside the vision chart table
        unit("Under 30, 37%", box(100, 600, 300, 620), "docling_table"),  # left out by the vision read
        unit("30-39, 39%", box(100, 700, 300, 720), "docling_table"),
        unit("[figure]", box(100, 800, 300, 900), "docling_table", "figure"),  # placeholders are not text
        unit("age bands", box(600, 900, 900, 920), "docling_table"),     # vision has it, its box is just off
        unit("buibeuew pue shaplouayeis", box(100, 950, 400, 970), "docling_table", conf=0.52),  # upside-down OCR
    ])
    out = fill_vision_gaps_from_ocr(vlm, ocr, 1000, 1000)
    added = [u.content_text for u in out.units if u.extractor == "docling_table"]
    assert added == ["Under 30, 37%", "30-39, 39%"]
    assert out.raw_metadata["ocr_gap_fill_units"] == 2 and out.tables == vlm.tables
    assert len(vlm.units) == 1  # the cached vision result is not changed


def test_vision_boxes_written_the_other_way_round_are_turned_to_match_ocr() -> None:
    """Within one Gemini reply some boxes can be x-first and others y-first: each box is checked on its own against
    the OCR lines carrying its words, and turned only when those lines sit clearly inside the turned box."""
    from src.extraction.extractors.base import ExtractedTable
    from src.extraction.router import align_vision_boxes_to_ocr

    def box(x0: float, y0: float, x1: float, y1: float) -> BBox:
        return BBox(x0=x0, y0=y0, x1=x1, y1=y1, coord_space="norm_1000", width=2550, height=3300)

    def unit(text: str, b: BBox | None, ex: str) -> ExtractedUnit:
        return ExtractedUnit(unit_type="text", content_text=text, bbox_json=b, confidence=0.95, extractor=ex)

    # true layout: payables table across the top (x 80-930, y 50-500), a note box bottom right
    table = ExtractedTable(table_title="Trade and other payables", flattened_headers=["In £m", "2024-25"],
                           rows_json=[["Trade payables", "7"], ["Accrued expenditure", "67"], ["Total", "74"]],
                           row_count=3, col_count=2, bbox_json=box(50, 80, 500, 930), extractor="vision_llm")  # x/y swapped
    note_turned = unit("Other payables contains £133m Pool Re investment creditors", box(600, 550, 640, 930), "vision_llm")
    heading_ok = unit("9. Trade and other payables", box(550, 20, 900, 45), "vision_llm")
    no_ocr = unit("A line OCR could not read", box(100, 900, 400, 920), "vision_llm")
    vlm = PageExtractionResult(physical_page_num=1, extractor="vision_llm", extractor_version="g", tables=[table],
                               units=[note_turned, heading_ok, no_ocr])
    ocr = PageExtractionResult(physical_page_num=1, extractor="docling_table", extractor_version="d", units=[
        unit("Trade payables 7", box(90, 100, 900, 120), "docling_table"),
        unit("Accrued expenditure 67", box(90, 130, 900, 150), "docling_table"),
        unit("Other payables contains £133m Pool Re", box(560, 605, 920, 620), "docling_table"),
        unit("investment creditors", box(560, 622, 800, 636), "docling_table"),
        unit("9. Trade and other payables", box(552, 22, 898, 44), "docling_table"),
    ])
    out = align_vision_boxes_to_ocr(vlm, ocr, 2550, 3300)
    t = out.tables[0].bbox_json
    assert (t.x0, t.y0, t.x1, t.y1) == (80, 50, 930, 500)
    n = out.units[0].bbox_json
    assert (n.x0, n.y0, n.x1, n.y1) == (550, 600, 930, 640)
    assert out.units[1].bbox_json == heading_ok.bbox_json  # already right
    assert out.units[2].bbox_json == no_ocr.bbox_json  # no OCR evidence: left as it is
    assert out.raw_metadata["boxes_turned_to_match_ocr"] == 2
    assert vlm.tables[0].bbox_json.x0 == 50  # the cached vision result is not changed
    # image_px boxes on a non-square page turn within the page's own scale
    from src.extraction.router import _transposed_box
    px = _transposed_box(BBox(x0=255, y0=660, x1=510, y1=990, coord_space="image_px", width=2550, height=3300))
    assert (px.x0, px.y0, px.x1, px.y1) == (510, 330, 765, 660)


def test_estimated_series_copying_another_series_is_dropped() -> None:
    from src.extraction.extractors.base import ExtractedTable
    from src.extraction.extractors.vision_llm import drop_copied_estimate_series

    def chart(rows: list[list[str]]) -> ExtractedTable:
        return ExtractedTable(table_title="LSEB trend", flattened_headers=["x_axis", "series_name", "value"],
                              rows_json=rows, row_count=len(rows), col_count=3, extractor="vision_llm")

    hmt = [["31-Mar-21", "HMT", "13.6%"], ["31-Mar-22", "HMT", "16.6%"]]
    copied = chart(hmt + [["31-Mar-21", "SCS Only", "~13.6%"], ["31-Mar-22", "SCS Only", "~16.6%"]])
    real = chart(hmt + [["31-Mar-21", "SCS Only", "~12%"], ["31-Mar-22", "SCS Only", "~16.6%"]])
    drop_copied_estimate_series([copied, real])
    assert copied.rows_json == hmt and copied.row_count == 2 and "SCS Only" not in (copied.markdown_text or "")
    assert real.row_count == 4


def test_vision_uses_its_own_gemini_model_when_set() -> None:
    from src.extraction.extractors.vision_llm import VisionLLMExtractor

    base = {"gemini_api_key": "k", "gemini_model": "qa-model", "local_only": False}
    assert VisionLLMExtractor(settings=Settings(**base, gemini_vision_model=""))._active_provider_and_model()[2] == "qa-model"
    own = Settings(**base, gemini_vision_model="vision-model")
    assert VisionLLMExtractor(settings=own)._active_provider_and_model()[2] == "vision-model"


def test_gemini_reply_box_order_is_detected_from_text_line_shapes() -> None:
    from src.extraction.extractors.vision_llm import reply_boxes_are_y_first

    lines = ["Lower socio-economic background", "HMT and SCS as at 31 March 2025:", "Aged bands 5 year trend:",
             "LSEB employees HMT and SCS trend:"]
    y_first = {"units": [{"content_text": t, "bbox_norm": [100 + 60 * i, 50, 120 + 60 * i, 450]} for i, t in enumerate(lines)]}
    x_first = {"units": [{"content_text": t, "bbox_norm": [50, 100 + 60 * i, 450, 120 + 60 * i]} for i, t in enumerate(lines)]}
    assert reply_boxes_are_y_first(y_first) is True
    assert reply_boxes_are_y_first(x_first) is False
    assert reply_boxes_are_y_first({"units": [{"content_text": "15.1%", "bbox_norm": [0, 0, 500, 10]}]}) is True


def test_table_total_check_flags_cells_rows_dont_add_up_to_and_allows_statement_layouts() -> None:
    from src.extraction.completeness import find_total_mismatches
    from src.extraction.extractors.base import ExtractedTable

    def tbl(rows: list[list[str]]) -> ExtractedTable:
        return ExtractedTable(table_title="T", flattened_headers=["Row", "A", "B"], rows_json=rows,
                              row_count=len(rows), col_count=3, extractor="vision_llm")

    # p96: Ministers misread as '-' (total 6), other column adds up
    bad = tbl([["Core department", "-", "2,572"], ["ALBs", "–", "1,004"], ["Total persons employed", "6", "3,576"]])
    assert find_total_mismatches([bad]) == ["T:Total persons employed:A"]
    ok = tbl([
        ["Budget", "", "611"], ["Spend:", "", ""],                     # a heading row starts a new section
        ["Pay", "202", "595"], ["Of which for Chair", "9", "23"],       # 'of which' is part of the row above
        ["Non-Pay", "1", "3"], ["Total spend", "203", "598"],
        ["Current liabilities", "", ""], ["Payable", "(4)", "–"], ["Total current liabilities", "(4)", "–"],
        ["Total net assets", "199", "598"],                              # = earlier totals added together
        ["Total assets less liabilities", "1", "2"],                     # not a sum of the rows above
        ["Item x", "1.04", "1"], ["Item y", "2.03", "1"], ["Total", "3.08", "2"],  # rounding: one unit per row
    ])
    assert find_total_mismatches([ok]) == []


def test_total_mismatch_fails_the_completeness_check(tmp_path) -> None:
    from src.extraction.completeness import evaluate_page_completeness
    from src.extraction.extractors.base import ExtractedTable
    import io
    from PIL import Image

    buf = io.BytesIO(); Image.new("RGB", (200, 200), "white").save(buf, format="PNG")
    # column B adds up, so the rows above are complete and column A's total is wrong
    table = ExtractedTable(table_title="T", flattened_headers=["Row", "A", "B"],
                           rows_json=[["x", "1", "4"], ["y", "2", "5"], ["Total", "9", "9"]],
                           row_count=3, col_count=3, extractor="vision_llm", confidence=0.95)
    res = PageExtractionResult(physical_page_num=1, extractor="vision_llm", extractor_version="g", tables=[table],
                               units=[ExtractedUnit(content_text="Table of values x y total", confidence=0.95, extractor="vision_llm")],
                               mean_confidence=0.95)
    report = evaluate_page_completeness(res, buf.getvalue(), Settings(data_dir=tmp_path))
    assert "table_total_mismatch:1" in report.reasons and not report.passed


def test_total_check_allows_a_continued_table_and_a_grand_total_of_a_total_plus_rows() -> None:
    from src.extraction.completeness import find_total_mismatches
    from src.extraction.extractors.base import ExtractedTable

    def tbl(rows: list[list[str]]) -> ExtractedTable:
        return ExtractedTable(table_title="T", flattened_headers=["Row", "A", "B"], rows_json=rows,
                              row_count=len(rows), col_count=3, extractor="vision_llm")

    # p201: the first rows are on the previous page, so no column adds up
    continued = tbl([["Cash", "42", "46"], ["Other debtors", "36", "91"], ["Total assets bearing credit risk", "6,583", "6,573"]])
    continued_dash = ExtractedTable(table_title="T", flattened_headers=["Row", "A", "B"], row_count=3, col_count=3,
                                    extractor="vision_llm",
                                    rows_json=[["Creditors", "322", "–"], ["Other", "150", "–"], ["Total", "493", "–"]])
    # p109: 'Total Budget and Non-budget' = 'Total Budget Expenditure' + 'Non-budget'
    grand = tbl([["Resource", "10", "5"], ["Capital", "20", "5"], ["Total Budget Expenditure", "30", "10"],
                 ["Non-Budget Expenditure", "–", "2"], ["Total Budget and Non-budget", "30", "12"]])
    # p116: a total over several sub-headed groups of rows
    across_headings = tbl([["Outturn", "5", "5"], ["Adjustments A", "", ""], ["a", "(3)", "1"], ["Adjustments B", "", ""],
                           ["b", "10", "1"], ["Total", "7", "2"]])  # the adjustments only, not 'Outturn' above them
    assert find_total_mismatches([continued, continued_dash, grand, across_headings]) == []
