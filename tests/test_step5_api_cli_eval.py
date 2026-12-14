"""Step 5 tests: FastAPI endpoints, Presentation UI serving, Typer CLI, and evaluate.py benchmarks."""

from __future__ import annotations

import json
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

import pymupdf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from src.api import create_app
from src.cli import app as cli_app
from src.config import Settings, get_settings
from src.db.connection import apply_schema, get_connection
from src.evaluate import EvalCase, run_benchmark_from_files


def test_fastapi_endpoints_and_ui_serving(tmp_path: Path) -> None:
    settings = Settings(
        local_only=True,
        ollama_base_url="http://127.0.0.1:39994",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    settings.ensure_directories()
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. GET / serves src/ui/index.html with all 4 tabs and zero hardcoded sample filenames
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        html = ui_resp.text
        assert "1. Ingest &amp; Profile" in html or "1. Ingest & Profile" in html
        assert "2. Email Thread &amp; Directives" in html or "2. Email Thread & Directives" in html
        assert "3. Storage &amp; Readback" in html or "3. Storage & Readback" in html
        assert "4. Ask &amp; Verified Answers" in html or "4. Ask & Verified Answers" in html
        assert "5. PDF Side-by-Side Inspector" in html
        assert "Original PDF Source" in html
        assert "Extracted Data" in html
        assert "Stored Data (PostgreSQL Chunks)" in html
        assert "Answer All Email Questions" in html
        assert "Verify Readback" in html
        assert "unseen_procurement_thread.eml" not in html
        assert "draft_vendor_quote.pdf" not in html

        # 2. POST /api/ingest accepts multi-.eml upload into one thread
        doc = pymupdf.open()
        doc.new_page(width=612, height=792).insert_textbox(
            pymupdf.Rect(50, 50, 560, 220),
            (
                "Approved Operations Contract OC-901: Standby generator fuel reserve "
                "must hold 72 hours at $2,400.00 per delivery. Contact: dispatch@ops.example."
            ),
            fontsize=11,
        )
        pdf_bytes = doc.tobytes()
        uid = uuid4().hex[:8]
        id1 = f"<api-1-{uid}@ops.example>"
        id2 = f"<api-2-{uid}@ops.example>"

        e1 = EmailMessage()
        e1["Message-ID"] = id1
        e1["From"] = "Ops <ops@ops.example>"
        e1["To"] = "Finance <fin@ops.example>"
        e1["Subject"] = f"Generator Contract {uid}"
        e1["Date"] = "Tue, 02 Dec 2025 09:00:00 +0000"
        e1.set_content("Initial message for OC-901.")

        e2 = EmailMessage()
        e2["Message-ID"] = id2
        e2["In-Reply-To"] = id1
        e2["References"] = id1
        e2["From"] = "Finance <fin@ops.example>"
        e2["To"] = "Ops <ops@ops.example>"
        e2["Subject"] = f"Re: Generator Contract {uid}"
        e2["Date"] = "Tue, 02 Dec 2025 11:00:00 +0000"
        e2.set_content(
            "What is the standby generator fuel reserve duration and delivery cost? "
            "What is the Lunar Base fuel allowance?"
        )
        e2.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename="oc_901.pdf")

        ingest_resp = client.post(
            "/api/ingest",
            files=[
                ("files", ("part1.eml", e1.as_bytes(), "message/rfc822")),
                ("files", ("part2.eml", e2.as_bytes(), "message/rfc822")),
            ],
        )
        assert ingest_resp.status_code == 200, ingest_resp.text
        ingest_data = ingest_resp.json()
        tid = ingest_data["thread_id"]
        assert ingest_data["message_count"] == 2
        assert ingest_data["chunk_count"] >= 2
        assert ingest_data["extracted_question_count"] == 2

        # 3. GET /api/threads
        threads_resp = client.get("/api/threads")
        assert threads_resp.status_code == 200
        assert any(t["thread_id"] == tid for t in threads_resp.json()["threads"])

        # 4. GET /api/threads/{thread_id}/status
        status_resp = client.get(f"/api/threads/{tid}/status")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["scan_receipts"][0]["verdict"] == "CLEAN"
        assert status_data["chunk_parity"]["parity_ok"] is True
        assert status_data["chunk_parity"]["max_token_count"] <= 420
        assert len(status_data["page_manifest"]) == 1

        # 5. GET /api/threads/{thread_id}/directives
        dir_resp = client.get(f"/api/threads/{tid}/directives")
        assert dir_resp.status_code == 200
        dir_data = dir_resp.json()
        assert len(dir_data["messages"]) == 2
        assert len(dir_data["resolution"]["extracted_questions"]) == 2

        # 6. POST /api/threads/{thread_id}/answer-all
        ans_all_resp = client.post(f"/api/threads/{tid}/answer-all")
        assert ans_all_resp.status_code == 200
        ans_all = ans_all_resp.json()
        assert ans_all["count"] == 2
        statuses = [item["answer"]["status"] for item in ans_all["answers"]]
        assert statuses == ["VERIFIED", "UNSUPPORTED"]

        # 7. POST /api/ask (with use_reranker=False toggle check)
        ask_resp = client.post(
            "/api/ask",
            json={
                "thread_id": tid,
                "question_text": "What is the dispatch contact for OC-901?",
                "use_reranker": False,
            },
        )
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert ask_data["answer"]["status"] == "VERIFIED"
        assert "dispatch@ops.example" in ask_data["answer"]["answer_text"]
        assert len(ask_data["evidence"]) >= 1

        # 8. POST /api/threads/{thread_id}/verify-readback
        rb_resp = client.post(f"/api/threads/{tid}/verify-readback")
        assert rb_resp.status_code == 200
        rb_data = rb_resp.json()
        assert rb_data["passed"] is True
        assert rb_data["chunk_parity_match"] is True

        # 9. GET /api/threads/{thread_id}/telemetry
        tel_resp = client.get(f"/api/threads/{tid}/telemetry")
        assert tel_resp.status_code == 200
        tel_data = tel_resp.json()
        assert len(tel_data["stages"]) >= 2
        assert tel_data["totals"]["calls"] > 0

        # 10. Side-by-side PDF page image & inspect endpoints
        sid = status_data["sources"][0]["source_id"]
        img_resp = client.get(f"/api/sources/{sid}/pages/1/image")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert img_resp.content.startswith(b"\x89PNG")
        assert int(img_resp.headers["x-image-width"]) > 0
        assert int(img_resp.headers["x-image-height"]) > 0

        insp_resp = client.get(f"/api/sources/{sid}/pages/1/inspect")
        assert insp_resp.status_code == 200
        insp = insp_resp.json()
        assert insp["source"]["attachment_filename"] == "oc_901.pdf"
        assert insp["page_manifest"]["physical_page_num"] == 1
        assert len(insp["extracted_units"]) >= 1
        assert insp["extracted_units"][0]["norm_box"] is not None
        assert 0.0 <= insp["extracted_units"][0]["norm_box"]["x0"] <= 1.0
        assert len(insp["stored_chunks"]) >= 1
        assert len(insp["stored_chunks"][0]["norm_boxes"]) >= 1


def test_cli_and_evaluate_on_unseen_fixture(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_ONLY", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:39993")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAW_ATTACHMENTS_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("QUARANTINE_DIR", str(tmp_path / "quarantine"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()

    eml_fixture = Path("tests/fixtures/unseen_procurement_thread.eml")
    cases_fixture = Path("tests/fixtures/unseen_benchmark_cases.json")
    assert eml_fixture.exists()
    assert cases_fixture.exists()

    apply_schema(settings=get_settings())
    with get_connection(get_settings()) as conn:
        conn.execute(
            "DELETE FROM threads WHERE thread_key = %s",
            ("rfc:<ops-1@northwind-supply.example>",),
        )
        conn.commit()

    runner = CliRunner()

    # 1. CLI ingest
    res_ingest = runner.invoke(cli_app, ["ingest", str(eml_fixture)])
    assert res_ingest.exit_code == 0, res_ingest.output
    summary = json.loads(res_ingest.output)
    tid = summary["thread_id"]
    assert summary["message_count"] == 3
    assert len(summary["sources"]) == 2
    assert summary["chunk_count"] >= 4

    # 2. CLI verify-readback
    res_rb = runner.invoke(cli_app, ["verify-readback", tid])
    assert res_rb.exit_code == 0, res_rb.output
    rb_json = json.loads(res_rb.output)
    assert rb_json["passed"] is True

    # 3. CLI answer-email exporting answers.json
    answers_out = tmp_path / "answers.json"
    res_ans = runner.invoke(cli_app, ["answer-email", tid, "--out", str(answers_out)])
    assert res_ans.exit_code == 0, res_ans.output
    assert answers_out.exists()
    exported = json.loads(answers_out.read_text(encoding="utf-8"))
    assert len(exported) == 3
    assert [a["status"] for a in exported] == ["VERIFIED", "VERIFIED", "UNSUPPORTED"]

    # 4. CLI ask
    res_ask = runner.invoke(cli_app, ["ask", tid, "What is the certification code on Annex B?"])
    assert res_ask.exit_code == 0, res_ask.output
    ask_json = json.loads(res_ask.output)
    assert ask_json["status"] == "VERIFIED"
    assert "NW-2026-OK" in ask_json["answer_text"]

    # 5. evaluate.py benchmark report
    raw_cases = json.loads(cases_fixture.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw_cases]
    report = run_benchmark_from_files([eml_fixture], cases, settings=get_settings())
    assert report.total_pages == 5
    assert report.extraction_completeness_rate >= 0.75
    assert report.retrieval_recall >= 0.75
    assert report.retrieval_f1 > 0.0
    assert report.exact_field_accuracy == 1.0
    assert report.a05_abstention_accuracy == 1.0
    assert all(report.a01_a05_receipts.values()), f"A01-A05 failure: {report.a01_a05_receipts}"
    assert report.reranker_ablation.with_reranker.query_count == 3
    assert report.total_ai_calls > 0
    get_settings.cache_clear()


def test_cli_retry_needs_review_updates_only_failed_pages(tmp_path: Path, monkeypatch) -> None:
    """Verify retry-needs-review processes only needs_review pages and leaves completed pages untouched."""
    import io
    from PIL import Image, ImageDraw, ImageFont
    import httpx
    from src.db.repository import ingest_eml_payloads, verify_readback
    from src.extraction.extractors.vision_llm import VisionLLMExtractor

    monkeypatch.setenv("LOCAL_ONLY", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:39992")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAW_ATTACHMENTS_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("QUARANTINE_DIR", str(tmp_path / "quarantine"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()

    # Build a 3-page PDF:
    # Page 1: clean digital text -> completed by PyMuPDF
    # Pages 2 & 3: chart title OCR + solid chart bars -> escalate in LOCAL_ONLY unreachable Ollama -> needs_review
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_textbox(
        pymupdf.Rect(50, 50, 560, 220),
        "Approved Baseline Contract: Standard freight fee is $320.00 per shipment.",
        fontsize=12,
    )
    try:
        chart_font: ImageFont.ImageFont = ImageFont.truetype("arial.ttf", size=28)
    except OSError:
        chart_font = ImageFont.load_default()
    for idx_bar, offset in enumerate((0, 90)):
        p_chart = doc.new_page(width=612, height=792)
        chart_img = Image.new("RGB", (900, 1200), "white")
        dc = ImageDraw.Draw(chart_img)
        dc.text((120, 80), f"QUARTERLY CHART SUMMARY PART {idx_bar + 2}", fill="black", font=chart_font)
        dc.rectangle([120, 400 + offset, 260, 1020], fill="black")
        dc.rectangle([380, 260 + offset, 520, 1020], fill="black")
        dc.rectangle([640, 320 + idx_bar * 60, 780, 1020], fill="black")
        buf = io.BytesIO()
        chart_img.save(buf, format="PNG")
        p_chart.insert_image(pymupdf.Rect(40, 40, 570, 750), stream=buf.getvalue())

    pdf_bytes = doc.tobytes()
    uid = uuid4().hex[:8]
    eml = EmailMessage()
    eml["Message-ID"] = f"<retry-{uid}@ops.example>"
    eml["From"] = "Ops <ops@ops.example>"
    eml["To"] = "Finance <fin@ops.example>"
    eml["Subject"] = f"Retry Test {uid}"
    eml["Date"] = "Thu, 11 Dec 2025 10:00:00 +0000"
    eml.set_content("Please check attached charts. What is the freight fee?")
    eml.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename="mixed_retry.pdf")

    cfg = get_settings()
    apply_schema(settings=cfg)
    with get_connection(cfg) as conn:
        summary = ingest_eml_payloads(conn, [("retry_test.eml", eml.as_bytes())], settings=cfg, resolve_thread=False)
        conn.commit()
        tid = summary.thread_id
        sid = summary.sources[0].source_id

        pm_before = conn.execute(
            """
            SELECT physical_page_num, status, selected_tool, escalated_to_vlm, confidence
            FROM page_manifest
            WHERE source_id = %s
            ORDER BY physical_page_num
            """,
            (str(sid),),
        ).fetchall()
        assert [(r["physical_page_num"], r["status"]) for r in pm_before] == [
            (1, "completed"),
            (2, "needs_review"),
            (3, "needs_review"),
        ]
        p1_chunk_ids_before = [
            str(r["chunk_id"])
            for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = %s AND physical_page_num = 1 ORDER BY chunk_id",
                (str(sid),),
            ).fetchall()
        ]
        p1_unit_ids_before = [
            str(r["unit_id"])
            for r in conn.execute(
                "SELECT unit_id FROM extracted_units WHERE source_id = %s AND physical_page_num = 1 ORDER BY unit_id",
                (str(sid),),
            ).fetchall()
        ]
        assert len(p1_chunk_ids_before) >= 1

    # Mock VisionLLMExtractor + sleep for CLI retry-needs-review
    monkeypatch.setenv("LOCAL_ONLY", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-retry-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    get_settings.cache_clear()

    vlm_calls: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr("src.db.repository.time.sleep", lambda sec: sleeps.append(float(sec)))

    def _mock_gemini_retry(request: httpx.Request) -> httpx.Response:
        call_num = len(vlm_calls) + 2
        vlm_calls.append(call_num)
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
                                                    "content_text": f"Recovered Chart Metrics Page {call_num}: Q1=$450, Q2=$780",
                                                    "bbox_norm": [40, 40, 960, 960],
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
                "usageMetadata": {"promptTokenCount": 310, "candidatesTokenCount": 55},
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_gemini_retry))
    monkeypatch.setattr(
        "src.db.repository.VisionLLMExtractor",
        lambda settings=None, telemetry=None: VisionLLMExtractor(
            settings=settings, telemetry=telemetry, http_client=mock_client
        ),
    )

    runner = CliRunner()
    res = runner.invoke(cli_app, ["retry-needs-review", str(sid), "--delay-seconds", "1.5"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source_id"] == str(sid)
    assert payload["retried_pages"] == [2, 3]
    assert payload["recovered_pages"] == [2, 3]
    assert payload["still_needs_review"] == []
    assert payload["updated_chunks"] >= 2
    assert len(vlm_calls) == 2
    assert sleeps == [1.5]

    # Verify Page 1 stayed completely untouched while Pages 2 & 3 recovered cleanly
    with get_connection(get_settings()) as conn:
        pm_after = conn.execute(
            """
            SELECT physical_page_num, status, selected_tool, escalated_to_vlm, confidence
            FROM page_manifest
            WHERE source_id = %s
            ORDER BY physical_page_num
            """,
            (str(sid),),
        ).fetchall()
        assert [(r["physical_page_num"], r["status"], r["escalated_to_vlm"]) for r in pm_after] == [
            (1, "completed", False),
            (2, "escalated", True),
            (3, "escalated", True),
        ]
        assert pm_after[0]["selected_tool"] == pm_before[0]["selected_tool"]
        assert "vision_llm" in str(pm_after[1]["selected_tool"])
        assert "vision_llm" in str(pm_after[2]["selected_tool"])

        p1_chunk_ids_after = [
            str(r["chunk_id"])
            for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = %s AND physical_page_num = 1 ORDER BY chunk_id",
                (str(sid),),
            ).fetchall()
        ]
        p1_unit_ids_after = [
            str(r["unit_id"])
            for r in conn.execute(
                "SELECT unit_id FROM extracted_units WHERE source_id = %s AND physical_page_num = 1 ORDER BY unit_id",
                (str(sid),),
            ).fetchall()
        ]
        assert p1_chunk_ids_after == p1_chunk_ids_before
        assert p1_unit_ids_after == p1_unit_ids_before

        recovered_chunks = conn.execute(
            """
            SELECT physical_page_num, content_text, token_count, (embedding IS NOT NULL) AS has_emb
            FROM chunks
            WHERE source_id = %s AND physical_page_num IN (2, 3)
            ORDER BY physical_page_num
            """,
            (str(sid),),
        ).fetchall()
        assert len(recovered_chunks) == 2
        assert all(c["has_emb"] and c["token_count"] <= 420 for c in recovered_chunks)
        assert "Recovered Chart Metrics Page 2" in recovered_chunks[0]["content_text"]
        assert "Recovered Chart Metrics Page 3" in recovered_chunks[1]["content_text"]

        vlm_logs = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ai_call_logs WHERE source_id = %s AND stage = 'extract_vision_llm' AND provider = 'gemini'",
            (str(sid),),
        ).fetchone()["cnt"]
        assert vlm_logs == 2

        rb = verify_readback(conn, tid)
        assert rb.passed is True
    get_settings.cache_clear()


def test_cli_recheck_anomalies_dry_run_and_bypass_cache(tmp_path: Path, monkeypatch) -> None:
    """Verify --recheck-anomalies --dry-run detects completed 7x1/sparse-Col tables, and non-dry-run bypasses stale cache."""
    from src.db.repository import ingest_eml_payloads, verify_readback
    from src.extraction.extractors.base import ExtractedTable, ExtractedUnit, PageExtractionResult
    from src.extraction.extractors.vision_llm import VisionLLMExtractor
    from src.extraction.router import ExtractionCache, auto_deskew_png
    import httpx

    monkeypatch.setenv("LOCAL_ONLY", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:39991")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAW_ATTACHMENTS_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("QUARANTINE_DIR", str(tmp_path / "quarantine"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()

    # Build a 3-page native digital PDF (all 3 pages initially ingest cleanly as status='completed')
    doc = pymupdf.open()
    for p_idx in range(1, 4):
        doc.new_page(width=612, height=792).insert_textbox(
            pymupdf.Rect(50, 50, 560, 220),
            f"Section {p_idx}: Baseline report metrics for page {p_idx}.",
            fontsize=12,
        )
    pdf_bytes = doc.tobytes()

    uid = uuid4().hex[:8]
    eml = EmailMessage()
    eml["Message-ID"] = f"<recheck-{uid}@ops.example>"
    eml["From"] = "Ops <ops@ops.example>"
    eml["To"] = "Fin <fin@ops.example>"
    eml["Subject"] = f"Anomaly Recheck {uid}"
    eml["Date"] = "Fri, 12 Dec 2025 10:00:00 +0000"
    eml.set_content("Review attached 3-page metrics PDF.")
    eml.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename="anomaly_check.pdf")

    cfg = get_settings()
    apply_schema(settings=cfg)
    with get_connection(cfg) as conn:
        summary = ingest_eml_payloads(conn, [("recheck.eml", eml.as_bytes())], settings=cfg, resolve_thread=False)
        tid = summary.thread_id
        sid = summary.sources[0].source_id

        # Seed structured_tables on completed pages:
        # Page 1: clean multi-column table -> must stay untouched
        # Page 2: degenerate 7x1 table -> must be flagged
        # Page 3: sparse >=40% empty + generic Col 2/Col 3 headers -> must be flagged
        seed_tables = [
            (str(uuid4()), str(sid), 1, "Clean Pricing", '["Plan", "Monthly"]', '[["B", "$200"]]', "| Plan | Monthly |\n| --- | --- |\n| B | $200 |", 1, 2),
            (str(uuid4()), str(sid), 2, "Chart Axis Dump", '["30%"]', '[["20%"], ["10%"], ["0%"]]', "| 30% |\n| --- |\n| 20% |", 3, 1),
            (str(uuid4()), str(sid), 3, "Sparse Fragmented", '["Category", "Col 2", "Col 3"]', '[["Q1", "", "—"], ["Q2", "—", ""], ["Q3", "10", ""]]', "| Category | Col 2 | Col 3 |\n| --- | --- | --- |", 3, 3),
        ]
        for tid_tbl, s_id, pnum, title, hdrs, rjson, md, rc, cc in seed_tables:
            conn.execute(
                """
                INSERT INTO structured_tables (
                    table_id, source_id, physical_page_num, table_title,
                    flattened_headers, rows_json, markdown_text, row_count, col_count, integrity_status
                )
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, 'valid')
                """,
                (tid_tbl, s_id, pnum, title, hdrs, rjson, md, rc, cc),
            )
        conn.execute("UPDATE page_manifest SET status = 'completed' WHERE source_id = %s", (str(sid),))
        conn.commit()

    # Pre-seed a STALE cache entry for Page 2 so we prove non-dry-run --recheck-anomalies bypasses it
    monkeypatch.setenv("LOCAL_ONLY", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-recheck-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    get_settings.cache_clear()

    cfg_vlm = get_settings()
    vlm_fp = VisionLLMExtractor(settings=cfg_vlm).cache_fingerprint()
    cache = ExtractionCache(cfg_vlm.extraction_cache_dir)
    doc_check = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    p2_raw = doc_check.load_page(1).get_pixmap(dpi=cfg_vlm.render_dpi, alpha=False).tobytes("png")
    doc_check.close()
    p2_desk, _, _, _ = auto_deskew_png(p2_raw, hint_orientation=0)
    stale_res = PageExtractionResult(
        physical_page_num=2,
        extractor="vision_llm",
        extractor_version="stale-test",
        units=[ExtractedUnit(unit_type="text", content_text="STALE CACHED TEXT", extractor="vision_llm")],
        tables=[],
        mean_confidence=0.95,
    )
    cache.put(cache.png_input_hash(p2_desk), "vision_llm", vlm_fp, stale_res)

    vlm_calls: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr("src.db.repository.time.sleep", lambda sec: sleeps.append(float(sec)))

    def _mock_gemini_recheck(request: httpx.Request) -> httpx.Response:
        call_num = len(vlm_calls) + 1
        vlm_calls.append(call_num)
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
                                                    "content_text": f"Fresh Vision Chart Summary Call {call_num}",
                                                    "bbox_norm": [40, 40, 960, 450],
                                                }
                                            ],
                                            "tables": [
                                                {
                                                    "table_title": f"Recovered Series Call {call_num}",
                                                    "flattened_headers": ["category", "series_name", "value"],
                                                    "rows": [["Q1", "Turnover", "18.2%"], ["Q2", "Turnover", "13.9%"]],
                                                    "detected_unit": "%",
                                                    "bbox_norm": [40, 460, 960, 920],
                                                }
                                            ],
                                            "confidence": 0.95,
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 250, "candidatesTokenCount": 75},
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_gemini_recheck))
    monkeypatch.setattr(
        "src.db.repository.VisionLLMExtractor",
        lambda settings=None, telemetry=None: VisionLLMExtractor(
            settings=settings, telemetry=telemetry, http_client=mock_client
        ),
    )

    runner = CliRunner()

    # 1. --recheck-anomalies --dry-run must report [2, 3] + reasons without calling VLM or changing DB
    dry_res = runner.invoke(
        cli_app,
        ["retry-needs-review", str(sid), "--recheck-anomalies", "--dry-run"],
    )
    assert dry_res.exit_code == 0, dry_res.output
    dry_payload = json.loads(dry_res.output)
    assert dry_payload["dry_run"] is True
    assert dry_payload["recheck_anomalies"] is True
    assert dry_payload["flagged_pages"] == [2, 3]
    assert "2" in dry_payload["anomaly_reasons"] and "3" in dry_payload["anomaly_reasons"]
    assert dry_payload["retried_pages"] == []
    assert len(vlm_calls) == 0

    with get_connection(get_settings()) as conn:
        statuses_after_dry = [
            r["status"]
            for r in conn.execute(
                "SELECT status FROM page_manifest WHERE source_id = %s ORDER BY physical_page_num",
                (str(sid),),
            ).fetchall()
        ]
        assert statuses_after_dry == ["completed", "completed", "completed"]

    # 2. Live --recheck-anomalies bypasses stale cache for Pages 2 & 3, leaving Page 1 completed & untouched
    live_res = runner.invoke(
        cli_app,
        ["retry-needs-review", str(sid), "--recheck-anomalies", "--delay-seconds", "1.25"],
    )
    assert live_res.exit_code == 0, live_res.output
    live_payload = json.loads(live_res.output)
    assert live_payload["dry_run"] is False
    assert live_payload["flagged_pages"] == [2, 3]
    assert live_payload["retried_pages"] == [2, 3]
    assert live_payload["recovered_pages"] == [2, 3]
    assert live_payload["still_needs_review"] == []
    assert len(vlm_calls) == 2  # bypassed stale Page 2 cache
    assert sleeps == [1.25]

    with get_connection(get_settings()) as conn:
        pm_final = conn.execute(
            "SELECT physical_page_num, status, escalated_to_vlm FROM page_manifest WHERE source_id = %s ORDER BY physical_page_num",
            (str(sid),),
        ).fetchall()
        assert [(r["physical_page_num"], r["status"], r["escalated_to_vlm"]) for r in pm_final] == [
            (1, "completed", False),
            (2, "escalated", True),
            (3, "escalated", True),
        ]
        p2_text = " ".join(
            r["content_text"]
            for r in conn.execute(
                "SELECT content_text FROM chunks WHERE source_id = %s AND physical_page_num = 2",
                (str(sid),),
            ).fetchall()
        )
        assert "Fresh Vision Chart Summary Call 1" in p2_text
        assert "STALE CACHED TEXT" not in p2_text
        assert verify_readback(conn, tid).passed is True
    get_settings.cache_clear()

