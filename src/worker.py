"""Durable background worker executing queued ingestion jobs with leases, heartbeats, and crash recovery."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Any
from uuid import UUID, uuid4

from src.config import Settings, get_settings
from src.db.connection import apply_schema, pooled_connection
from src.db.repository import ingest_eml_payloads
from src.jobs.queue import JobQueue, JobRecord
from src.telemetry import TelemetryLogger

logger = logging.getLogger(__name__)


class JobWorker:
    """Claims queued PostgreSQL jobs via SKIP LOCKED and processes them with per-page checkpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        worker_id: str | None = None,
        poll_interval_seconds: float = 0.5,
        apply_schema_on_start: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.queue = JobQueue(self.settings)
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:6]}"
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self.apply_schema_on_start = apply_schema_on_start
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def process_one(self) -> JobRecord | None:
        """Attempt to claim and execute a single ready job; returns the final JobRecord or None."""
        with pooled_connection(self.settings) as claim_conn:
            job = self.queue.claim_next_job(claim_conn, self.worker_id)
            claim_conn.commit()
        if job is None:
            return None

        return self._execute_claimed_job(job)

    def _execute_claimed_job(self, job: JobRecord) -> JobRecord:
        hb_stop = threading.Event()
        cancel_flag = {"cancelled": bool(job.cancel_requested)}
        hb_interval = max(0.5, float(self.settings.job_heartbeat_interval_seconds))

        def _heartbeat_loop() -> None:
            while not hb_stop.wait(hb_interval):
                try:
                    with pooled_connection(self.settings) as hb_conn:
                        req_cancel = self.queue.heartbeat_job(hb_conn, job.job_id, self.worker_id)
                        hb_conn.commit()
                        if req_cancel:
                            cancel_flag["cancelled"] = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Heartbeat failed for job=%s: %s", job.job_id, exc)

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name=f"hb-{str(job.job_id)[:8]}")
        hb_thread.start()

        last_state: dict[str, Any] = {
            "thread_id": job.thread_id,
            "source_id": job.source_id,
            "processed": job.processed_pages,
            "total": job.total_pages,
        }

        try:
            payloads = self.queue.load_spooled_payloads(job)
            with pooled_connection(self.settings) as work_conn:
                tel = TelemetryLogger(conn=work_conn)

                def _on_stage(
                    stage: str,
                    tid: UUID | None,
                    sid: UUID | None,
                    processed: int,
                    total: int,
                ) -> None:
                    last_state["thread_id"] = tid or last_state["thread_id"]
                    last_state["source_id"] = sid or last_state["source_id"]
                    last_state["processed"] = processed
                    last_state["total"] = total
                    status_val = stage if stage in {"PROFILING", "EXTRACTING", "INDEXING", "RESOLVING"} else None
                    req_cancel = self.queue.heartbeat_job(
                        work_conn,
                        job.job_id,
                        self.worker_id,
                        status=status_val,
                        current_stage=stage.lower(),
                        thread_id=tid,
                        source_id=sid,
                        processed_pages=processed,
                        total_pages=total,
                    )
                    if req_cancel:
                        cancel_flag["cancelled"] = True

                def _on_page_checkpoint(
                    sid: UUID,
                    page_num: int,
                    status: str,
                    selected_tool: str,
                ) -> None:
                    self.queue.record_page_checkpoint(
                        work_conn,
                        job_id=job.job_id,
                        source_id=sid,
                        physical_page_num=page_num,
                        status=status,
                        selected_tool=selected_tool,
                    )

                def _is_cancelled() -> bool:
                    if cancel_flag["cancelled"]:
                        return True
                    row = work_conn.execute(
                        "SELECT cancel_requested FROM processing_jobs WHERE job_id = %s",
                        (str(job.job_id),),
                    ).fetchone()
                    if row is not None and bool(row["cancel_requested"]):
                        cancel_flag["cancelled"] = True
                    return cancel_flag["cancelled"]

                summary = ingest_eml_payloads(
                    work_conn,
                    payloads,
                    settings=self.settings,
                    telemetry=tel,
                    job_id=job.job_id,
                    commit_per_page=True,
                    on_stage=_on_stage,
                    on_page_checkpoint=_on_page_checkpoint,
                    cancel_check=_is_cancelled,
                )
                primary_sid = (
                    summary.sources[0].source_id
                    if summary.sources
                    else last_state["source_id"]
                )
                final_total = sum(s.physical_page_count for s in summary.sources) or last_state["total"]
                final_job = self.queue.mark_job_completed(
                    work_conn,
                    job.job_id,
                    self.worker_id,
                    thread_id=summary.thread_id,
                    source_id=primary_sid,
                    processed_pages=final_total,
                    total_pages=final_total,
                    result_json=summary.model_dump(mode="json"),
                )
                work_conn.commit()
                return final_job
        except Exception as exc:  # noqa: BLE001
            logger.warning("Job %s execution stopped: %s", job.job_id, exc)
            with pooled_connection(self.settings) as err_conn:
                updated = self.queue.mark_job_failed_or_retry(err_conn, job, self.worker_id, exc)
                err_conn.commit()
                return updated
        finally:
            hb_stop.set()
            hb_thread.join(timeout=2.0)

    def run_forever(self) -> None:
        """Poll for jobs until stop() is signaled."""
        if self.apply_schema_on_start:
            apply_schema(settings=self.settings)
        logger.info("JobWorker started worker_id=%s", self.worker_id)
        while not self._stop_event.is_set():
            try:
                processed = self.process_one()
                if processed is not None:
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.exception("JobWorker poll loop error (%s): %s", self.worker_id, exc)
            self._stop_event.wait(self.poll_interval_seconds)
        logger.info("JobWorker stopped worker_id=%s", self.worker_id)

    def start_background(self) -> None:
        """Launch the worker loop in a daemon background thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self.run_forever,
            daemon=True,
            name=f"job-worker-{self.worker_id}",
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal graceful worker stop and join background thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    worker = JobWorker()
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        worker.stop()
