"""Epic 1 tests: PostgreSQL SKIP LOCKED queue, leases, crash resume checkpoints, cancellation, and v1 async APIs."""

from __future__ import annotations

import time
from email.message import EmailMessage
from pathlib import Path
from uuid import UUID, uuid4

import pymupdf
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.db.connection import apply_schema, close_pools, pooled_connection
from src.db.repository import verify_readback
from src.extraction.router import ExtractionRouter
from src.jobs.queue import IdempotencyConflictError, JobQueue
from src.worker import JobWorker


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    params: dict[str, object] = {
        "local_only": True,
        "ollama_base_url": "http://127.0.0.1:39994",
        "data_dir": tmp_path,
        "raw_attachments_dir": tmp_path / "raw",
        "quarantine_dir": tmp_path / "quarantine",
        "extraction_cache_dir": tmp_path / "cache",
        "job_spool_dir": tmp_path / "spool",
        "job_lease_seconds": 30,
        "job_heartbeat_interval_seconds": 1.0,
        "job_retry_base_delay_seconds": 0.1,
        "job_max_retries": 2,
    }
    params.update(overrides)
    cfg = Settings(**params)  # type: ignore[arg-type]
    cfg.ensure_directories()
    return cfg


def _build_eml_with_pages(page_texts: list[str], *, subject_tag: str) -> bytes:
    doc = pymupdf.open()
    for txt in page_texts:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(pymupdf.Rect(50, 50, 560, 260), txt, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    msg = EmailMessage()
    msg["Message-ID"] = f"<epic1-{subject_tag}@ops.example>"
    msg["From"] = "Ops <ops@ops.example>"
    msg["To"] = "Finance <fin@ops.example>"
    msg["Subject"] = f"Epic1 Job Test {subject_tag}"
    msg["Date"] = "Wed, 03 Dec 2025 10:00:00 +0000"
    msg.set_content(f"Please process report {subject_tag}. What is the total budget?")
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=f"doc_{subject_tag}.pdf")
    return msg.as_bytes()


def _cleanup_job_and_thread(cfg: Settings, job_id: UUID | None, thread_id: UUID | None) -> None:
    with pooled_connection(cfg) as conn:
        if job_id is not None:
            jrow = conn.execute("SELECT thread_id FROM processing_jobs WHERE job_id = %s", (str(job_id),)).fetchone()
            if thread_id is None and jrow and jrow["thread_id"]:
                thread_id = UUID(str(jrow["thread_id"]))
            conn.execute("DELETE FROM processing_jobs WHERE job_id = %s", (str(job_id),))
        if thread_id is not None:
            conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(thread_id),))
        conn.commit()


def test_skip_locked_idempotency_and_lease_recovery(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    apply_schema(settings=cfg)
    queue = JobQueue(cfg)
    tag = uuid4().hex[:8]
    eml_a = _build_eml_with_pages(["Page 1 budget is $1,200."], subject_tag=f"a-{tag}")
    eml_b = _build_eml_with_pages(["Page 1 budget is $9,900."], subject_tag=f"b-{tag}")
    idem_key = f"idem-{tag}"
    job_id: UUID | None = None

    try:
        with pooled_connection(cfg) as conn:
            job1, created1 = queue.enqueue_ingest_job(conn, [("a.eml", eml_a)], idempotency_key=idem_key)
            job_id = job1.job_id
            assert created1 is True
            assert job1.status == "QUEUED"

            # Same idempotency key + same payload returns existing job
            job_replay, created_replay = queue.enqueue_ingest_job(conn, [("a.eml", eml_a)], idempotency_key=idem_key)
            assert created_replay is False
            assert job_replay.job_id == job1.job_id

            # Same key + different payload raises IdempotencyConflictError
            try:
                queue.enqueue_ingest_job(conn, [("b.eml", eml_b)], idempotency_key=idem_key)
                raise AssertionError("Expected IdempotencyConflictError")
            except IdempotencyConflictError:
                pass
            conn.commit()

        # Concurrent claim via SKIP LOCKED: worker 1 holds lock inside uncommitted txn, worker 2 skips it
        with pooled_connection(cfg) as c1, pooled_connection(cfg) as c2:
            claimed1 = queue.claim_next_job(c1, "worker-1")
            claimed2 = queue.claim_next_job(c2, "worker-2")
            assert claimed1 is not None and claimed1.job_id == job_id
            assert claimed2 is None or claimed2.job_id != job_id
            c1.commit()
            c2.commit()

        # Simulate worker crash by expiring lease_expires_at in the past
        with pooled_connection(cfg) as conn:
            conn.execute(
                "UPDATE processing_jobs SET lease_expires_at = NOW() - INTERVAL '10 seconds' WHERE job_id = %s",
                (str(job_id),),
            )
            stats = queue.reclaim_expired_leases(conn)
            assert stats["requeued"] >= 1
            recovered = queue.get_job(conn, job_id)
            assert recovered.status == "RETRY_WAIT"
            assert recovered.retry_count == 1
            assert recovered.error_code == "LEASE_EXPIRED"

            # Exhaust remaining retry budget -> next expired lease transitions to FAILED
            conn.execute(
                """
                UPDATE processing_jobs
                SET status = 'EXTRACTING',
                    worker_id = 'worker-dead',
                    retry_count = max_retries,
                    lease_expires_at = NOW() - INTERVAL '10 seconds'
                WHERE job_id = %s
                """,
                (str(job_id),),
            )
            stats2 = queue.reclaim_expired_leases(conn)
            assert stats2["failed"] >= 1
            failed_job = queue.get_job(conn, job_id)
            assert failed_job.status == "FAILED"
            assert failed_job.error_code == "MAX_RETRIES_EXCEEDED"
            conn.commit()
    finally:
        _cleanup_job_and_thread(cfg, job_id, None)
        close_pools()


def test_crash_resume_skips_checkpointed_pages(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_settings(tmp_path, job_max_retries=2)
    apply_schema(settings=cfg)
    queue = JobQueue(cfg)
    tag = uuid4().hex[:8]
    eml_bytes = _build_eml_with_pages(
        [
            "Page 1 approved vendor Alpha.",
            "Page 2 approved amount $5,500.",
            "Page 3 delivery SLA is 5 business days.",
        ],
        subject_tag=f"resume-{tag}",
    )

    processed_calls: list[int] = []
    orig_process = ExtractionRouter._process_single_page
    crashed_once = {"done": False}

    def _crash_on_page3(self, *args, **kwargs):
        pnum = kwargs["profile"].physical_page_num
        processed_calls.append(pnum)
        if pnum == 3 and not crashed_once["done"]:
            crashed_once["done"] = True
            raise RuntimeError("Simulated transient worker failure on page 3")
        return orig_process(self, *args, **kwargs)

    monkeypatch.setattr(ExtractionRouter, "_process_single_page", _crash_on_page3)

    job_id: UUID | None = None
    thread_id: UUID | None = None
    try:
        with pooled_connection(cfg) as conn:
            job, _ = queue.enqueue_ingest_job(conn, [("resume.eml", eml_bytes)], idempotency_key=f"res-{tag}")
            job_id = job.job_id
            conn.commit()

        worker = JobWorker(cfg, worker_id="worker-crash-test")
        after_crash = worker.process_one()
        assert after_crash is not None
        assert after_crash.status == "RETRY_WAIT"
        assert after_crash.retry_count == 1
        assert after_crash.processed_pages == 2
        assert after_crash.total_pages == 3
        thread_id = after_crash.thread_id
        assert processed_calls == [1, 2, 3]

        # Wait past 0.1s retry backoff, then resume via second worker
        time.sleep(0.25)
        processed_calls.clear()
        resumed = JobWorker(cfg, worker_id="worker-resume-test").process_one()
        assert resumed is not None
        assert resumed.status == "COMPLETED"
        assert resumed.processed_pages == 3
        assert resumed.total_pages == 3
        # Pages 1 and 2 were checkpointed and MUST NOT be re-extracted on resume!
        assert processed_calls == [3]

        with pooled_connection(cfg) as conn:
            report = verify_readback(conn, resumed.thread_id)
            assert report.passed is True
            assert report.chunk_parity_match is True
    finally:
        _cleanup_job_and_thread(cfg, job_id, thread_id)
        close_pools()


def test_v1_async_ingest_api_cancel_and_retry(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, enable_embedded_worker=True)
    app = create_app(cfg)
    tag = uuid4().hex[:8]
    eml_bytes = _build_eml_with_pages(
        ["Page 1 final price is $4,200.00.", "Page 2 contract term is 24 months."],
        subject_tag=f"api-{tag}",
    )

    job_id: UUID | None = None
    thread_id: UUID | None = None
    cancel_job_id: UUID | None = None
    try:
        with TestClient(app) as client:
            idem = f"api-idem-{tag}"
            resp = client.post(
                "/api/v1/ingest",
                files=[("files", ("async_test.eml", eml_bytes, "message/rfc822"))],
                headers={"Idempotency-Key": idem},
            )
            assert resp.status_code == 202
            body = resp.json()
            job_id = UUID(body["job_id"])
            assert body["reused"] is False
            assert body["status_url"] == f"/api/v1/jobs/{job_id}"

            # Replay same key + payload -> reused=True
            replay = client.post(
                "/api/v1/ingest",
                files=[("files", ("async_test.eml", eml_bytes, "message/rfc822"))],
                headers={"Idempotency-Key": idem},
            )
            assert replay.status_code == 202
            assert replay.json()["job_id"] == str(job_id)
            assert replay.json()["reused"] is True

            # Different payload with same key -> 409 Conflict
            diff_eml = _build_eml_with_pages(["Different payload"], subject_tag=f"diff-{tag}")
            conflict = client.post(
                "/api/v1/ingest",
                files=[("files", ("diff.eml", diff_eml, "message/rfc822"))],
                headers={"Idempotency-Key": idem},
            )
            assert conflict.status_code == 409

            # Poll GET /api/v1/jobs/{job_id} until embedded worker completes it
            final_status = None
            for _ in range(80):
                st = client.get(f"/api/v1/jobs/{job_id}")
                assert st.status_code == 200
                data = st.json()
                assert "spool_dir" not in data  # Never leak internal paths
                if data["status"] in {"COMPLETED", "FAILED"}:
                    final_status = data
                    break
                time.sleep(0.25)

            assert final_status is not None
            assert final_status["status"] == "COMPLETED"
            assert final_status["progress_pct"] == 100.0
            assert final_status["checkpoints_completed"] == 2
            assert final_status["result_json"]["chunk_count"] >= 2
            thread_id = UUID(final_status["thread_id"])

            # Cannot cancel already COMPLETED job -> 409 Conflict
            cancel_done = client.post(f"/api/v1/jobs/{job_id}/cancel")
            assert cancel_done.status_code == 409

        # Also test queued cancel + manual retry with embedded worker disabled
        cfg_no_worker = _make_settings(tmp_path / "nw", enable_embedded_worker=False)
        app_nw = create_app(cfg_no_worker)
        with TestClient(app_nw) as client_nw:
            sub = client_nw.post(
                "/api/v1/ingest",
                files=[("files", ("cancel.eml", eml_bytes, "message/rfc822"))],
            )
            assert sub.status_code == 202
            cancel_job_id = UUID(sub.json()["job_id"])

            c_resp = client_nw.post(f"/api/v1/jobs/{cancel_job_id}/cancel")
            assert c_resp.status_code == 200
            assert c_resp.json()["status"] == "CANCELLED"

            r_resp = client_nw.post(f"/api/v1/jobs/{cancel_job_id}/retry")
            assert r_resp.status_code == 200
            assert r_resp.json()["status"] == "QUEUED"
    finally:
        _cleanup_job_and_thread(cfg, job_id, thread_id)
        _cleanup_job_and_thread(cfg, cancel_job_id, None)
        close_pools()
