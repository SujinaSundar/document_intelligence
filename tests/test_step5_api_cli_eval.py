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
