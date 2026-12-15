"""PostgreSQL-backed durable job queue with SKIP LOCKED, worker leases, heartbeats, crash recovery, and per-page checkpoints."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
import psycopg
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.router import JobCancelledError
from src.intake.malware_scanner import ClamAVUnavailableError, MalwareScanError

JobStatus = Literal[
    "QUEUED",
    "PROFILING",
    "EXTRACTING",
    "INDEXING",
    "RESOLVING",
    "RETRY_WAIT",
    "CANCEL_REQUESTED",
    "CANCELLED",
    "COMPLETED",
    "FAILED",
]

TERMINAL_JOB_STATES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
ACTIVE_JOB_STATES: frozenset[str] = frozenset(
    {"PROFILING", "EXTRACTING", "INDEXING", "RESOLVING", "CANCEL_REQUESTED"}
)


class IdempotencyConflictError(ValueError):
    """Raised when an Idempotency-Key is reused with a different request payload."""


class JobNotFoundError(LookupError):
    """Raised when a requested job_id does not exist."""


class JobNotCancellableError(RuntimeError):
    """Raised when attempting to cancel a job that is already in a terminal state."""


class JobRecord(BaseModel):
    """Serializable view of a row in processing_jobs."""

    job_id: UUID
    idempotency_key: str | None = None
    payload_sha256: str
    workflow_type: str = "ingest_eml"
    status: JobStatus
    current_stage: str
    thread_id: UUID | None = None
    source_id: UUID | None = None
    spool_dir: str
    total_pages: int = 0
    processed_pages: int = 0
    retry_count: int = 0
    max_retries: int = 3
    next_run_at: datetime
    worker_id: str | None = None
    lease_expires_at: datetime | None = None
    heartbeat_at: datetime | None = None
    cancel_requested: bool = False
    error_code: str | None = None
    error_summary: str | None = None
    result_json: dict[str, Any] | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    updated_at: datetime


def _safe_filename(filename: str) -> str:
    base = Path(filename.replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base) or "upload.eml"


def compute_payload_sha256(eml_files: list[tuple[str, bytes]]) -> str:
    """Compute a stable SHA-256 across an ordered list of (filename, raw_bytes)."""
    h = hashlib.sha256()
    for name, raw in eml_files:
        file_hash = hashlib.sha256(raw).hexdigest()
        h.update(f"{_safe_filename(name)}:{len(raw)}:{file_hash};".encode("utf-8"))
    return h.hexdigest()


def _sanitize_error_summary(exc: BaseException) -> str:
    msg = f"{type(exc).__name__}: {exc}".strip()
    # Redact potential query-string tokens or Windows/POSIX absolute file paths before persisting
    msg = re.sub(r"(?:api[_-]?key|token|password|secret)=\S+", "[REDACTED]", msg, flags=re.IGNORECASE)
    return msg[:400]


def classify_job_error(exc: BaseException) -> tuple[str, bool]:
    """Map an exception into (error_code, is_retryable)."""
    if isinstance(exc, ClamAVUnavailableError):
        return "MALWARE_SCAN_UNAVAILABLE", True
    if isinstance(exc, MalwareScanError):
        return "DOCUMENT_INFECTED", False
    if isinstance(exc, ValueError):
        low = str(exc).lower()
        if "password" in low or "encrypted" in low:
            return "PASSWORD_REQUIRED", False
        if "429" in low or "rate limit" in low:
            return "RATE_LIMITED", True
        return "DOCUMENT_CORRUPT", False
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code if exc.response is not None else 0
        if code == 429:
            return "RATE_LIMITED", True
        if code >= 500:
            return "PROVIDER_UNAVAILABLE", True
        return "EXTRACTION_FAILED", False
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, psycopg.OperationalError)):
        return "PROVIDER_UNAVAILABLE", True
    return "EXTRACTION_FAILED", True


def _row_to_job(row: dict[str, Any]) -> JobRecord:
    return JobRecord(
        job_id=UUID(str(row["job_id"])),
        idempotency_key=row["idempotency_key"],
        payload_sha256=str(row["payload_sha256"]),
        workflow_type=str(row["workflow_type"]),
        status=row["status"],
        current_stage=str(row["current_stage"]),
        thread_id=UUID(str(row["thread_id"])) if row.get("thread_id") else None,
        source_id=UUID(str(row["source_id"])) if row.get("source_id") else None,
        spool_dir=str(row["spool_dir"]),
        total_pages=int(row["total_pages"] or 0),
        processed_pages=int(row["processed_pages"] or 0),
        retry_count=int(row["retry_count"] or 0),
        max_retries=int(row["max_retries"] or 0),
        next_run_at=row["next_run_at"],
        worker_id=row["worker_id"],
        lease_expires_at=row["lease_expires_at"],
        heartbeat_at=row["heartbeat_at"],
        cancel_requested=bool(row["cancel_requested"]),
        error_code=row["error_code"],
        error_summary=row["error_summary"],
        result_json=row["result_json"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        updated_at=row["updated_at"],
    )


class JobQueue:
    """Durable PostgreSQL job queue operations."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def enqueue_ingest_job(
        self,
        conn: psycopg.Connection,
        eml_files: list[tuple[str, bytes]],
        *,
        idempotency_key: str | None = None,
        max_retries: int | None = None,
    ) -> tuple[JobRecord, bool]:
        """Spool .eml bytes cleanly and insert or replay a QUEUED job. Returns (job, created_new)."""
        if not eml_files:
            raise ValueError("At least one .eml payload is required")
        self.settings.ensure_directories()

        payload_sha = compute_payload_sha256(eml_files)
        norm_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None

        if norm_key is not None:
            existing = conn.execute(
                "SELECT * FROM processing_jobs WHERE idempotency_key = %s",
                (norm_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_sha256"]) != payload_sha:
                    raise IdempotencyConflictError(
                        f"Idempotency-Key {norm_key!r} already used with a different payload"
                    )
                return _row_to_job(existing), False

        job_id = uuid4()
        spool_path = self.settings.job_spool_dir / str(job_id)
        spool_path.mkdir(parents=True, exist_ok=True)
        manifest_items: list[dict[str, str]] = []
        for idx, (orig_name, raw) in enumerate(eml_files):
            safe_name = f"{idx:03d}_{_safe_filename(orig_name)}"
            (spool_path / safe_name).write_bytes(raw)
            manifest_items.append({"disk_name": safe_name, "original_name": orig_name})
        (spool_path / "manifest.json").write_text(
            json.dumps(manifest_items, indent=2),
            encoding="utf-8",
        )

        retries_cap = self.settings.job_max_retries if max_retries is None else max(0, max_retries)
        row = conn.execute(
            """
            INSERT INTO processing_jobs (
                job_id, idempotency_key, payload_sha256, workflow_type,
                status, current_stage, spool_dir, max_retries
            )
            VALUES (%s, %s, %s, 'ingest_eml', 'QUEUED', 'queued', %s, %s)
            RETURNING *
            """,
            (str(job_id), norm_key, payload_sha, str(spool_path), retries_cap),
        ).fetchone()
        assert row is not None
        return _row_to_job(row), True

    @staticmethod
    def load_spooled_payloads(job: JobRecord) -> list[tuple[str, bytes]]:
        """Load spooled .eml payloads for a claimed job."""
        spool_path = Path(job.spool_dir)
        manifest_path = spool_path / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"Spool manifest missing for job {job.job_id}")
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        payloads: list[tuple[str, bytes]] = []
        for entry in entries:
            disk_name = str(entry["disk_name"])
            orig_name = str(entry["original_name"])
            file_path = (spool_path / disk_name).resolve()
            if file_path.parent != spool_path.resolve() or not file_path.is_file():
                raise ValueError(f"Spooled attachment missing or unsafe: {disk_name}")
            payloads.append((orig_name, file_path.read_bytes()))
        return payloads

    @staticmethod
    def get_job(conn: psycopg.Connection, job_id: UUID) -> JobRecord:
        row = conn.execute(
            "SELECT * FROM processing_jobs WHERE job_id = %s",
            (str(job_id),),
        ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id} not found")
        return _row_to_job(row)

    @staticmethod
    def list_jobs(conn: psycopg.Connection, *, limit: int = 50) -> list[JobRecord]:
        rows = conn.execute(
            "SELECT * FROM processing_jobs ORDER BY created_at DESC LIMIT %s",
            (max(1, min(500, limit)),),
        ).fetchall()
        return [_row_to_job(r) for r in rows]

    def reclaim_expired_leases(self, conn: psycopg.Connection) -> dict[str, int]:
        """Recover crashed/timed-out active jobs whose worker lease has expired."""
        base_delay = float(self.settings.job_retry_base_delay_seconds)
        expired_rows = conn.execute(
            """
            SELECT job_id, retry_count, max_retries, cancel_requested
            FROM processing_jobs
            WHERE status IN ('PROFILING', 'EXTRACTING', 'INDEXING', 'RESOLVING', 'CANCEL_REQUESTED')
              AND lease_expires_at IS NOT NULL
              AND lease_expires_at < NOW()
            FOR UPDATE SKIP LOCKED
            """
        ).fetchall()

        reclaimed_retry = 0
        reclaimed_failed = 0
        reclaimed_cancelled = 0
        for row in expired_rows:
            jid = str(row["job_id"])
            if bool(row["cancel_requested"]):
                conn.execute(
                    """
                    UPDATE processing_jobs
                    SET status = 'CANCELLED',
                        current_stage = 'cancelled',
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        finished_at = NOW(),
                        updated_at = NOW()
                    WHERE job_id = %s
                    """,
                    (jid,),
                )
                reclaimed_cancelled += 1
                continue

            retries = int(row["retry_count"] or 0)
            max_retries = int(row["max_retries"] or 0)
            if retries < max_retries:
                backoff_sec = min(300.0, base_delay * (2**retries))
                conn.execute(
                    """
                    UPDATE processing_jobs
                    SET status = 'RETRY_WAIT',
                        current_stage = 'retrying',
                        retry_count = retry_count + 1,
                        next_run_at = NOW() + make_interval(secs => %s),
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        error_code = 'LEASE_EXPIRED',
                        error_summary = 'Worker lease expired; scheduled automatic resume from checkpoints',
                        updated_at = NOW()
                    WHERE job_id = %s
                    """,
                    (backoff_sec, jid),
                )
                reclaimed_retry += 1
            else:
                conn.execute(
                    """
                    UPDATE processing_jobs
                    SET status = 'FAILED',
                        current_stage = 'failed',
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        error_code = 'MAX_RETRIES_EXCEEDED',
                        error_summary = 'Worker lease expired and retry budget exhausted',
                        finished_at = NOW(),
                        updated_at = NOW()
                    WHERE job_id = %s
                    """,
                    (jid,),
                )
                reclaimed_failed += 1

        # Also cancel any still-queued jobs that received cancel_requested before claim
        cancelled_q = conn.execute(
            """
            UPDATE processing_jobs
            SET status = 'CANCELLED',
                current_stage = 'cancelled',
                finished_at = NOW(),
                updated_at = NOW()
            WHERE status IN ('QUEUED', 'RETRY_WAIT')
              AND cancel_requested = TRUE
            """
        )
        reclaimed_cancelled += int(cancelled_q.rowcount or 0)
        return {
            "requeued": reclaimed_retry,
            "failed": reclaimed_failed,
            "cancelled": reclaimed_cancelled,
        }

    def claim_next_job(self, conn: psycopg.Connection, worker_id: str) -> JobRecord | None:
        """Reclaim expired leases and atomically claim the next ready job using SKIP LOCKED."""
        self.reclaim_expired_leases(conn)
        lease_secs = float(self.settings.job_lease_seconds)
        row = conn.execute(
            """
            WITH next_job AS (
                SELECT job_id
                FROM processing_jobs
                WHERE status IN ('QUEUED', 'RETRY_WAIT')
                  AND next_run_at <= NOW()
                  AND cancel_requested = FALSE
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            UPDATE processing_jobs j
            SET status = 'PROFILING',
                current_stage = 'starting',
                worker_id = %s,
                lease_expires_at = NOW() + make_interval(secs => %s),
                heartbeat_at = NOW(),
                started_at = COALESCE(j.started_at, NOW()),
                updated_at = NOW()
            FROM next_job
            WHERE j.job_id = next_job.job_id
            RETURNING j.*
            """,
            (worker_id, lease_secs),
        ).fetchone()
        return _row_to_job(row) if row is not None else None

    def heartbeat_job(
        self,
        conn: psycopg.Connection,
        job_id: UUID,
        worker_id: str,
        *,
        status: JobStatus | None = None,
        current_stage: str | None = None,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        processed_pages: int | None = None,
        total_pages: int | None = None,
    ) -> bool:
        """Extend the worker lease and update progress; returns cancel_requested flag."""
        lease_secs = float(self.settings.job_lease_seconds)
        row = conn.execute(
            """
            UPDATE processing_jobs
            SET lease_expires_at = NOW() + make_interval(secs => %s),
                heartbeat_at = NOW(),
                status = COALESCE(%s, status),
                current_stage = COALESCE(%s, current_stage),
                thread_id = COALESCE(%s, thread_id),
                source_id = COALESCE(%s, source_id),
                processed_pages = COALESCE(%s, processed_pages),
                total_pages = COALESCE(%s, total_pages),
                updated_at = NOW()
            WHERE job_id = %s
              AND worker_id = %s
              AND status NOT IN ('COMPLETED', 'FAILED', 'CANCELLED')
            RETURNING cancel_requested
            """,
            (
                lease_secs,
                status,
                current_stage,
                str(thread_id) if thread_id else None,
                str(source_id) if source_id else None,
                processed_pages,
                total_pages,
                str(job_id),
                worker_id,
            ),
        ).fetchone()
        if row is None:
            return False
        return bool(row["cancel_requested"])

    @staticmethod
    def record_page_checkpoint(
        conn: psycopg.Connection,
        *,
        job_id: UUID,
        source_id: UUID,
        physical_page_num: int,
        status: str,
        selected_tool: str | None,
        stage: str = "extracted",
        error_message: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO job_page_checkpoints (
                job_id, source_id, physical_page_num, stage, status, selected_tool, error_message, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (job_id, source_id, physical_page_num) DO UPDATE SET
                stage = EXCLUDED.stage,
                status = EXCLUDED.status,
                selected_tool = EXCLUDED.selected_tool,
                error_message = EXCLUDED.error_message,
                updated_at = NOW()
            """,
            (
                str(job_id),
                str(source_id),
                physical_page_num,
                stage,
                status,
                selected_tool,
                error_message,
            ),
        )

    @staticmethod
    def mark_job_completed(
        conn: psycopg.Connection,
        job_id: UUID,
        worker_id: str,
        *,
        thread_id: UUID | None,
        source_id: UUID | None,
        processed_pages: int,
        total_pages: int,
        result_json: dict[str, Any],
    ) -> JobRecord:
        row = conn.execute(
            """
            UPDATE processing_jobs
            SET status = 'COMPLETED',
                current_stage = 'completed',
                thread_id = COALESCE(%s, thread_id),
                source_id = COALESCE(%s, source_id),
                processed_pages = %s,
                total_pages = %s,
                result_json = %s::jsonb,
                worker_id = NULL,
                lease_expires_at = NULL,
                error_code = NULL,
                error_summary = NULL,
                finished_at = NOW(),
                updated_at = NOW()
            WHERE job_id = %s AND worker_id = %s
            RETURNING *
            """,
            (
                str(thread_id) if thread_id else None,
                str(source_id) if source_id else None,
                processed_pages,
                total_pages,
                json.dumps(result_json),
                str(job_id),
                worker_id,
            ),
        ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id} lost worker ownership before completion")
        return _row_to_job(row)

    @staticmethod
    def mark_job_cancelled(
        conn: psycopg.Connection,
        job_id: UUID,
        worker_id: str | None = None,
    ) -> JobRecord:
        row = conn.execute(
            """
            UPDATE processing_jobs
            SET status = 'CANCELLED',
                current_stage = 'cancelled',
                worker_id = NULL,
                lease_expires_at = NULL,
                finished_at = NOW(),
                updated_at = NOW()
            WHERE job_id = %s
              AND (%s::text IS NULL OR worker_id = %s OR worker_id IS NULL)
            RETURNING *
            """,
            (str(job_id), worker_id, worker_id),
        ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id} not found")
        return _row_to_job(row)

    def mark_job_failed_or_retry(
        self,
        conn: psycopg.Connection,
        job: JobRecord,
        worker_id: str,
        exc: BaseException,
    ) -> JobRecord:
        if isinstance(exc, JobCancelledError):
            return self.mark_job_cancelled(conn, job.job_id, worker_id=worker_id)

        error_code, retryable = classify_job_error(exc)
        summary = _sanitize_error_summary(exc)
        if retryable and job.retry_count < job.max_retries:
            base = float(self.settings.job_retry_base_delay_seconds)
            jitter = random.uniform(0.0, min(1.0, base * 0.25))
            backoff = min(300.0, base * (2**job.retry_count) + jitter)
            row = conn.execute(
                """
                UPDATE processing_jobs
                SET status = 'RETRY_WAIT',
                    current_stage = 'retry_wait',
                    retry_count = retry_count + 1,
                    next_run_at = NOW() + make_interval(secs => %s),
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    error_code = %s,
                    error_summary = %s,
                    updated_at = NOW()
                WHERE job_id = %s AND worker_id = %s
                RETURNING *
                """,
                (backoff, error_code, summary, str(job.job_id), worker_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                UPDATE processing_jobs
                SET status = 'FAILED',
                    current_stage = 'failed',
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    error_code = %s,
                    error_summary = %s,
                    finished_at = NOW(),
                    updated_at = NOW()
                WHERE job_id = %s AND worker_id = %s
                RETURNING *
                """,
                (error_code, summary, str(job.job_id), worker_id),
            ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job.job_id} lost worker ownership during failure update")
        return _row_to_job(row)

    @staticmethod
    def request_cancel(conn: psycopg.Connection, job_id: UUID) -> JobRecord:
        """Request cancellation; immediately cancels QUEUED/RETRY_WAIT jobs or signals active worker."""
        row = conn.execute(
            "SELECT * FROM processing_jobs WHERE job_id = %s FOR UPDATE",
            (str(job_id),),
        ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id} not found")
        status = str(row["status"])
        if status in TERMINAL_JOB_STATES:
            raise JobNotCancellableError(f"Job {job_id} is already in terminal state {status}")

        if status in {"QUEUED", "RETRY_WAIT"}:
            upd = conn.execute(
                """
                UPDATE processing_jobs
                SET cancel_requested = TRUE,
                    status = 'CANCELLED',
                    current_stage = 'cancelled',
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    finished_at = NOW(),
                    updated_at = NOW()
                WHERE job_id = %s
                RETURNING *
                """,
                (str(job_id),),
            ).fetchone()
        else:
            upd = conn.execute(
                """
                UPDATE processing_jobs
                SET cancel_requested = TRUE,
                    status = 'CANCEL_REQUESTED',
                    updated_at = NOW()
                WHERE job_id = %s
                RETURNING *
                """,
                (str(job_id),),
            ).fetchone()
        assert upd is not None
        return _row_to_job(upd)

    @staticmethod
    def retry_job(
        conn: psycopg.Connection,
        job_id: UUID,
        *,
        reset_checkpoints: bool = False,
    ) -> JobRecord:
        """Requeue a FAILED or CANCELLED job, preserving checkpoints unless reset_checkpoints=True."""
        row = conn.execute(
            "SELECT * FROM processing_jobs WHERE job_id = %s FOR UPDATE",
            (str(job_id),),
        ).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id} not found")
        status = str(row["status"])
        if status in ACTIVE_JOB_STATES or status == "QUEUED":
            raise JobNotCancellableError(f"Cannot manually retry active/queued job in state {status}")

        if reset_checkpoints:
            conn.execute(
                "DELETE FROM job_page_checkpoints WHERE job_id = %s",
                (str(job_id),),
            )

        upd = conn.execute(
            """
            UPDATE processing_jobs
            SET status = 'QUEUED',
                current_stage = 'queued',
                cancel_requested = FALSE,
                next_run_at = NOW(),
                worker_id = NULL,
                lease_expires_at = NULL,
                error_code = NULL,
                error_summary = NULL,
                finished_at = NULL,
                max_retries = GREATEST(max_retries, retry_count + 1),
                updated_at = NOW()
            WHERE job_id = %s
            RETURNING *
            """,
            (str(job_id),),
        ).fetchone()
        assert upd is not None
        return _row_to_job(upd)
