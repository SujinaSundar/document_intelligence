"""Step 5: FastAPI REST API + single-page Presentation UI serving."""

from __future__ import annotations

import json
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

import cv2
import numpy as np
import pymupdf
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.db.connection import apply_schema, close_pools, pooled_connection
from src.db.repository import (
    IngestThreadSummary,
    get_thread_messages,
    get_thread_sources,
    ingest_eml_payloads,
    list_page_extraction_runs,
    list_source_logical_tables,
    rollback_page_extraction_run,
    verify_readback,
)
from src.extraction.router import auto_deskew_png
from src.intake.malware_scanner import ClamAVScanner, ClamAVUnavailableError
from src.jobs.queue import (
    IdempotencyConflictError,
    JobNotCancellableError,
    JobNotFoundError,
    JobQueue,
    JobRecord,
)
from src.qa.retriever import HybridRetriever
from src.qa.thread_resolver import ThreadResolver
from src.qa.verifier import QAPipeline, VerifiedAnswer
from src.security import (
    TenantContext,
    authenticate_request,
    configure_logging,
    get_request_id,
    record_audit_log,
    reset_request_id,
    set_request_id,
)
from src.telemetry import TelemetryLogger
from src.worker import JobWorker

UI_HTML_PATH = Path(__file__).with_name("ui") / "index.html"


class AskRequest(BaseModel):
    """Ad-hoc question payload for POST /api/ask."""

    thread_id: UUID
    question_text: str = Field(min_length=1)
    use_reranker: bool = True


class RollbackExtractionRequest(BaseModel):
    """Target historical run_id for non-destructive page extraction rollback."""

    run_id: UUID


class CitedEvidenceSnippet(BaseModel):
    """Source chunk + optional parent table markdown surfaced for UI display."""

    chunk_id: UUID
    source_id: UUID | None = None
    chunk_type: str
    attachment_filename: str | None = None
    physical_page_num: int | None = None
    content_text: str
    parent_table_markdown: str | None = None


class EnrichedAnswerResponse(BaseModel):
    """Verified or UNSUPPORTED answer with expanded evidence snippets."""

    answer: VerifiedAnswer
    evidence: list[CitedEvidenceSnippet] = Field(default_factory=list)


class JobSubmitResponse(BaseModel):
    """202 Accepted response for asynchronous document ingestion jobs."""

    job_id: UUID
    status: str
    status_url: str
    idempotency_key: str | None = None
    reused: bool = False
    created_at: str


class JobStatusResponse(BaseModel):
    """Public status/progress view of a durable processing job (no internal filesystem paths)."""

    job_id: UUID
    idempotency_key: str | None = None
    workflow_type: str
    status: str
    current_stage: str
    thread_id: UUID | None = None
    source_id: UUID | None = None
    total_pages: int = 0
    processed_pages: int = 0
    progress_pct: float = 0.0
    checkpoints_completed: int = 0
    retry_count: int = 0
    max_retries: int = 3
    cancel_requested: bool = False
    error_code: str | None = None
    error_summary: str | None = None
    result_json: dict[str, Any] | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str


def _to_job_status_response(job: JobRecord, checkpoints_completed: int = 0) -> JobStatusResponse:
    total = max(0, job.total_pages)
    done = max(0, job.processed_pages)
    pct = 100.0 if job.status == "COMPLETED" else (round(min(100.0, (done / total) * 100.0), 1) if total > 0 else 0.0)
    return JobStatusResponse(
        job_id=job.job_id,
        idempotency_key=job.idempotency_key,
        workflow_type=job.workflow_type,
        status=job.status,
        current_stage=job.current_stage,
        thread_id=job.thread_id,
        source_id=job.source_id,
        total_pages=total,
        processed_pages=done,
        progress_pct=pct,
        checkpoints_completed=checkpoints_completed,
        retry_count=job.retry_count,
        max_retries=job.max_retries,
        cancel_requested=job.cancel_requested,
        error_code=job.error_code,
        error_summary=job.error_summary,
        result_json=job.result_json,
        created_at=job.created_at.isoformat(),
        started_at=job.started_at.isoformat() if job.started_at else None,
        finished_at=job.finished_at.isoformat() if job.finished_at else None,
        updated_at=job.updated_at.isoformat(),
    )


def _normalize_bbox(bbox_json: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize stored BBox dict into [0..1] display-image fractions."""
    if not isinstance(bbox_json, dict):
        return None
    try:
        x0 = float(bbox_json["x0"])
        y0 = float(bbox_json["y0"])
        x1 = float(bbox_json["x1"])
        y1 = float(bbox_json["y1"])
    except (KeyError, TypeError, ValueError):
        return None

    coord_space = str(bbox_json.get("coord_space") or "image_px")
    if coord_space == "norm_1000":
        src_w, src_h = 1000.0, 1000.0
    else:
        src_w = float(bbox_json.get("width") or 0.0)
        src_h = float(bbox_json.get("height") or 0.0)
    if src_w <= 0.0 or src_h <= 0.0:
        return None

    nx0 = max(0.0, min(1.0, min(x0, x1) / src_w))
    ny0 = max(0.0, min(1.0, min(y0, y1) / src_h))
    nx1 = max(0.0, min(1.0, max(x0, x1) / src_w))
    ny1 = max(0.0, min(1.0, max(y0, y1) / src_h))
    return {
        "x0": round(nx0, 6),
        "y0": round(ny0, 6),
        "x1": round(nx1, 6),
        "y1": round(ny1, 6),
        "coord_space": coord_space,
    }


def _resolve_cached_table_bboxes(
    cache_dir: Path,
    physical_page_num: int,
    db_tables: list[dict[str, Any]],
    selected_tool: str | None,
) -> dict[str, dict[str, Any]]:
    """Resolve normalized table bounding boxes from cached Stage 2/3 page results if available."""
    if not db_tables or not cache_dir.exists():
        return {}

    page_token_spaced = f'"physical_page_num": {physical_page_num}'
    page_token_compact = f'"physical_page_num":{physical_page_num}'

    candidates: list[Path] = []
    if selected_tool:
        prefix = "docling_" if selected_tool.startswith("docling") else f"{selected_tool}_"
        candidates.extend(cache_dir.glob(f"{prefix}*.json"))
    seen = {p for p in candidates}
    for p in cache_dir.glob("*.json"):
        if p not in seen:
            candidates.append(p)

    cached_tables: list[dict[str, Any]] = []
    for path in candidates:
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if page_token_spaced not in raw_text and page_token_compact not in raw_text:
            continue
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        if int(payload.get("physical_page_num") or 0) != physical_page_num:
            continue
        for tbl in payload.get("tables") or []:
            if isinstance(tbl, dict) and tbl.get("bbox_json"):
                cached_tables.append(tbl)
        if cached_tables and selected_tool and payload.get("extractor") == selected_tool:
            break

    if not cached_tables:
        return {}

    resolved: dict[str, dict[str, Any]] = {}
    used_indices: set[int] = set()
    for db_tbl in db_tables:
        tid = str(db_tbl["table_id"])
        db_md = str(db_tbl.get("markdown_text") or "").strip()
        for idx, c_tbl in enumerate(cached_tables):
            if idx in used_indices:
                continue
            c_md = str(c_tbl.get("markdown_text") or "").strip()
            if db_md and c_md and db_md == c_md:
                norm = _normalize_bbox(c_tbl.get("bbox_json"))
                if norm is not None:
                    resolved[tid] = norm
                    used_indices.add(idx)
                    break
    return resolved


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return 0, 0


def _render_source_page_png(
    cfg: Settings,
    *,
    source_row: dict[str, Any],
    page_num: int,
    selected_tool: str | None,
    orientation_angle: int,
    unit_bboxes: list[dict[str, Any]],
) -> tuple[bytes, int, int]:
    """Render and cache a PDF page PNG matching the active extractor's orientation frame."""
    pdf_path = Path(str(source_row["raw_bytes_path"]))
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"PDF file missing on disk: {pdf_path.name}")

    # Determine whether extractor operated on deskewed raster vs raw upright PyMuPDF coords
    use_deskew = (selected_tool or "") not in ("", "pymupdf")
    if not use_deskew and unit_bboxes:
        # Fallback: if all stored unit bboxes use raster/norm_1000 space, match deskewed raster
        use_deskew = any(
            str(b.get("coord_space") or "") in ("image_px", "norm_1000")
            for b in unit_bboxes
            if isinstance(b, dict)
        )

    cache_root = cfg.data_dir / "ui_page_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    sha_prefix = str(source_row["sha256"])[:16]
    cache_name = f"{sha_prefix}_p{page_num}_{'deskew300' if use_deskew else 'raw'}_rot{orientation_angle}_v2.png"
    cache_path = cache_root / cache_name
    if cache_path.exists():
        cached_bytes = cache_path.read_bytes()
        img_w, img_h = _png_dimensions(cached_bytes)
        if img_w > 0 and img_h > 0:
            return cached_bytes, img_w, img_h

    doc = pymupdf.open(pdf_path)
    try:
        if page_num < 1 or page_num > len(doc):
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_num} out of bounds (1..{len(doc)})",
            )
        page = doc.load_page(page_num - 1)
        # Visual extractors run deskew at 300 DPI; render at 300 DPI before auto_deskew_png
        # so 90/270 orientation selection matches stored bounding boxes identically.
        render_dpi = 300.0 if use_deskew else 150.0
        scale = render_dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        raw_png = pix.tobytes("png")
        raw_w, raw_h = int(pix.width), int(pix.height)
    finally:
        doc.close()

    if use_deskew:
        deskewed_png, img_w, img_h, _ = auto_deskew_png(
            raw_png, hint_orientation=int(orientation_angle or 0)
        )
        # Downsample 50% for fast browser rendering while preserving exact orientation & [0..1] aspect
        arr = np.frombuffer(deskewed_png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and max(img_w, img_h) > 1800:
            scaled = cv2.resize(
                img,
                (max(1, img_w // 2), max(1, img_h // 2)),
                interpolation=cv2.INTER_AREA,
            )
            ok, enc = cv2.imencode(".png", scaled)
            if ok:
                png_bytes = enc.tobytes()
                img_h, img_w = scaled.shape[:2]
            else:
                png_bytes = deskewed_png
        else:
            png_bytes = deskewed_png
    else:
        png_bytes, img_w, img_h = raw_png, raw_w, raw_h

    cache_path.write_bytes(png_bytes)
    return png_bytes, img_w, img_h


def _enrich_answer(conn: Any, ans: VerifiedAnswer) -> EnrichedAnswerResponse:
    if not ans.cited_chunk_ids:
        return EnrichedAnswerResponse(answer=ans, evidence=[])

    cids = [str(cid) for cid in ans.cited_chunk_ids]
    rows = conn.execute(
        """
        SELECT c.chunk_id, c.source_id, c.chunk_type, c.physical_page_num, c.content_text,
               s.attachment_filename, st.markdown_text AS parent_table_markdown
        FROM chunks c
        LEFT JOIN sources s ON s.source_id = c.source_id
        LEFT JOIN structured_tables st ON st.table_id = c.parent_table_id
        WHERE c.chunk_id = ANY(%s::uuid[])
        """,
        (cids,),
    ).fetchall()
    by_id = {str(r["chunk_id"]): r for r in rows}
    snippets: list[CitedEvidenceSnippet] = []
    for cid in cids:
        r = by_id.get(cid)
        if r is None:
            continue
        snippets.append(
            CitedEvidenceSnippet(
                chunk_id=UUID(cid),
                source_id=UUID(str(r["source_id"])) if r["source_id"] else None,
                chunk_type=str(r["chunk_type"]),
                attachment_filename=r["attachment_filename"],
                physical_page_num=r["physical_page_num"],
                content_text=str(r["content_text"]),
                parent_table_markdown=r["parent_table_markdown"],
            )
        )
    return EnrichedAnswerResponse(answer=ans, evidence=snippets)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create configured FastAPI application (supports test settings injection)."""
    cfg = settings or get_settings()

    embedded_worker: JobWorker | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal embedded_worker
        configure_logging(json_logs=cfg.log_format_json)
        cfg.ensure_directories()
        try:
            apply_schema(settings=cfg)
        except Exception:
            # Allow app creation even if DB boots concurrently; endpoints handle DB errors cleanly.
            pass
        if cfg.enable_embedded_worker:
            embedded_worker = JobWorker(
                cfg,
                poll_interval_seconds=0.25,
                apply_schema_on_start=False,
            )
            embedded_worker.start_background()
        try:
            yield
        finally:
            if embedded_worker is not None:
                embedded_worker.stop(timeout=10.0)
                embedded_worker = None
            close_pools()

    application = FastAPI(
        title="Autonomous Email-to-Answer Intelligence Subsystem",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def correlation_and_auth_middleware(request: Request, call_next: Any) -> Response:
        req_token = set_request_id(request.headers.get("X-Request-ID"))
        req_id = get_request_id()
        try:
            if request.url.path.startswith("/api/"):
                try:
                    request.state.tenant = authenticate_request(request, cfg)
                except HTTPException as exc:
                    resp = JSONResponse(
                        status_code=exc.status_code,
                        content={"detail": exc.detail},
                        headers=dict(exc.headers or {}),
                    )
                    resp.headers["X-Request-ID"] = req_id
                    return resp
            else:
                request.state.tenant = TenantContext()

            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            reset_request_id(req_token)

    def _req_tenant(request: Request) -> TenantContext:
        return getattr(request.state, "tenant", None) or TenantContext()

    @application.get("/healthz")
    def healthz() -> Response:
        db_ok = False
        clamav_ok = False
        try:
            with pooled_connection(cfg) as conn:
                conn.execute("SELECT 1").fetchone()
                db_ok = True
        except Exception:
            db_ok = False
        try:
            ClamAVScanner(cfg).ping()
            clamav_ok = True
        except Exception:
            clamav_ok = False
        status_code = 200 if (db_ok and clamav_ok) else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ok" if status_code == 200 else "degraded",
                "postgres": db_ok,
                "clamav": clamav_ok,
                "auth_enabled": cfg.api_auth_enabled,
            },
        )

    @application.get("/", response_class=HTMLResponse)
    def serve_ui() -> Any:
        if not UI_HTML_PATH.exists():
            return HTMLResponse("<h1>Presentation UI not yet built</h1>", status_code=200)
        return FileResponse(UI_HTML_PATH, media_type="text/html")

    @application.post("/api/ingest", response_model=IngestThreadSummary)
    async def api_ingest(
        request: Request,
        files: list[UploadFile] = File(...),
    ) -> IngestThreadSummary:
        payloads: list[tuple[str, bytes]] = []
        total_size = 0
        for f in files:
            raw = await f.read()
            total_size += len(raw)
            if total_size > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded payload exceeds limit ({cfg.max_upload_bytes} bytes)",
                )
            payloads.append((f.filename or "upload.eml", raw))
        if not payloads:
            raise HTTPException(status_code=400, detail="No .eml files uploaded")

        tenant = _req_tenant(request)
        try:
            with pooled_connection(cfg) as conn:
                summary = ingest_eml_payloads(conn, payloads, settings=cfg)
                record_audit_log(
                    conn,
                    tenant_id=tenant.tenant_id,
                    actor=tenant.actor,
                    action="ingest_sync",
                    resource_type="thread",
                    resource_id=str(summary.thread_id),
                    status_code=200,
                    details={"sources": len(summary.sources), "quarantined": summary.quarantined_count},
                )
                conn.commit()
                return summary
        except ClamAVUnavailableError as exc:
            raise HTTPException(status_code=503, detail=f"ClamAV fail-closed: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_queue = JobQueue(cfg)

    @application.post("/api/v1/ingest", status_code=202, response_model=JobSubmitResponse)
    async def api_v1_ingest_async(
        request: Request,
        files: list[UploadFile] = File(...),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JobSubmitResponse:
        payloads: list[tuple[str, bytes]] = []
        total_size = 0
        for f in files:
            raw = await f.read()
            total_size += len(raw)
            if total_size > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded payload exceeds limit ({cfg.max_upload_bytes} bytes)",
                )
            payloads.append((f.filename or "upload.eml", raw))
        if not payloads:
            raise HTTPException(status_code=400, detail="No .eml files uploaded")
        tenant = _req_tenant(request)
        try:
            with pooled_connection(cfg) as conn:
                job, created_new = job_queue.enqueue_ingest_job(
                    conn,
                    payloads,
                    idempotency_key=idempotency_key,
                )
                record_audit_log(
                    conn,
                    tenant_id=tenant.tenant_id,
                    actor=tenant.actor,
                    action="ingest_async_enqueue",
                    resource_type="processing_job",
                    resource_id=str(job.job_id),
                    status_code=202,
                    details={"reused": not created_new},
                )
                conn.commit()
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return JobSubmitResponse(
            job_id=job.job_id,
            status=job.status,
            status_url=f"/api/v1/jobs/{job.job_id}",
            idempotency_key=job.idempotency_key,
            reused=not created_new,
            created_at=job.created_at.isoformat(),
        )

    @application.get("/api/v1/jobs")
    def api_v1_list_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            jobs = [
                j
                for j in job_queue.list_jobs(conn, limit=limit)
                if conn.execute(
                    "SELECT 1 FROM processing_jobs WHERE job_id = %s AND tenant_id = %s",
                    (str(j.job_id), str(tenant.tenant_id)),
                ).fetchone()
                is not None
            ]
            cp_rows = conn.execute(
                """
                SELECT job_id, COUNT(*) AS cnt
                FROM job_page_checkpoints
                WHERE status != 'failed'
                GROUP BY job_id
                """
            ).fetchall()
        cp_map = {str(r["job_id"]): int(r["cnt"]) for r in cp_rows}
        return {
            "jobs": [
                _to_job_status_response(j, cp_map.get(str(j.job_id), 0)).model_dump(mode="json")
                for j in jobs
            ]
        }

    @application.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def api_v1_get_job(request: Request, job_id: UUID) -> JobStatusResponse:
        tenant = _req_tenant(request)
        try:
            with pooled_connection(cfg) as conn:
                job = job_queue.get_job(conn, job_id)
                owner = conn.execute(
                    "SELECT 1 FROM processing_jobs WHERE job_id = %s AND tenant_id = %s",
                    (str(job_id), str(tenant.tenant_id)),
                ).fetchone()
                if owner is None:
                    raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
                cp_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM job_page_checkpoints WHERE job_id = %s AND status != 'failed'",
                    (str(job_id),),
                ).fetchone()
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _to_job_status_response(job, int(cp_row["cnt"]) if cp_row else 0)

    @application.post("/api/v1/jobs/{job_id}/cancel", response_model=JobStatusResponse)
    def api_v1_cancel_job(request: Request, job_id: UUID) -> JobStatusResponse:
        tenant = _req_tenant(request)
        try:
            with pooled_connection(cfg) as conn:
                owner = conn.execute(
                    "SELECT 1 FROM processing_jobs WHERE job_id = %s AND tenant_id = %s",
                    (str(job_id), str(tenant.tenant_id)),
                ).fetchone()
                if owner is None:
                    raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
                job = job_queue.request_cancel(conn, job_id)
                cp_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM job_page_checkpoints WHERE job_id = %s AND status != 'failed'",
                    (str(job_id),),
                ).fetchone()
                record_audit_log(
                    conn,
                    tenant_id=tenant.tenant_id,
                    actor=tenant.actor,
                    action="job_cancel",
                    resource_type="processing_job",
                    resource_id=str(job_id),
                    status_code=200,
                )
                conn.commit()
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobNotCancellableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _to_job_status_response(job, int(cp_row["cnt"]) if cp_row else 0)

    @application.post("/api/v1/jobs/{job_id}/retry", response_model=JobStatusResponse)
    def api_v1_retry_job(
        request: Request,
        job_id: UUID,
        reset_checkpoints: bool = False,
    ) -> JobStatusResponse:
        tenant = _req_tenant(request)
        try:
            with pooled_connection(cfg) as conn:
                owner = conn.execute(
                    "SELECT 1 FROM processing_jobs WHERE job_id = %s AND tenant_id = %s",
                    (str(job_id), str(tenant.tenant_id)),
                ).fetchone()
                if owner is None:
                    raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
                job = job_queue.retry_job(conn, job_id, reset_checkpoints=reset_checkpoints)
                cp_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM job_page_checkpoints WHERE job_id = %s AND status != 'failed'",
                    (str(job_id),),
                ).fetchone()
                record_audit_log(
                    conn,
                    tenant_id=tenant.tenant_id,
                    actor=tenant.actor,
                    action="job_retry",
                    resource_type="processing_job",
                    resource_id=str(job_id),
                    status_code=200,
                    details={"reset_checkpoints": reset_checkpoints},
                )
                conn.commit()
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobNotCancellableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _to_job_status_response(job, int(cp_row["cnt"]) if cp_row else 0)

    @application.get("/api/threads")
    def api_list_threads(request: Request) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            rows = conn.execute(
                """
                SELECT t.thread_id, t.thread_key, t.subject, t.created_at,
                       (SELECT COUNT(*) FROM email_messages m WHERE m.thread_id = t.thread_id) AS message_count,
                       (SELECT COUNT(*) FROM sources s WHERE s.thread_id = t.thread_id) AS source_count,
                       (SELECT COUNT(*) FROM answers a WHERE a.thread_id = t.thread_id) AS answer_count
                FROM threads t
                WHERE t.tenant_id = %s
                ORDER BY t.created_at DESC
                """,
                (str(tenant.tenant_id),),
            ).fetchall()
        return {
            "threads": [
                {
                    "thread_id": str(r["thread_id"]),
                    "thread_key": r["thread_key"],
                    "subject": r["subject"] or "(no subject)",
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    "message_count": int(r["message_count"]),
                    "source_count": int(r["source_count"]),
                    "answer_count": int(r["answer_count"]),
                }
                for r in rows
            ]
        }

    @application.get("/api/threads/{thread_id}/status")
    def api_thread_status(request: Request, thread_id: UUID) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            t_row = conn.execute(
                "SELECT thread_id, thread_key, subject, created_at FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(thread_id), str(tenant.tenant_id)),
            ).fetchone()
            if t_row is None:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")

            sources = get_thread_sources(conn, thread_id)
            source_ids = [str(s["source_id"]) for s in sources]

            scan_receipts: list[dict[str, Any]] = []
            manifest_rows: list[dict[str, Any]] = []
            if source_ids:
                sr_rows = conn.execute(
                    """
                    SELECT sr.receipt_id, sr.source_id, s.attachment_filename,
                           sr.engine_version, sr.verdict, sr.signature,
                           sr.quarantine_path, sr.scanned_at
                    FROM scan_receipts sr
                    JOIN sources s ON s.source_id = sr.source_id
                    WHERE sr.source_id = ANY(%s::uuid[])
                    ORDER BY sr.scanned_at DESC
                    """,
                    (source_ids,),
                ).fetchall()
                scan_receipts = [
                    {
                        "receipt_id": str(r["receipt_id"]),
                        "source_id": str(r["source_id"]),
                        "attachment_filename": r["attachment_filename"],
                        "engine_version": r["engine_version"],
                        "verdict": r["verdict"],
                        "signature": r["signature"],
                        "quarantine_path": r["quarantine_path"],
                        "scanned_at": r["scanned_at"].isoformat() if r["scanned_at"] else None,
                    }
                    for r in sr_rows
                ]

                pm_rows = conn.execute(
                    """
                    SELECT pm.source_id, s.attachment_filename, pm.physical_page_num,
                           pm.page_type, pm.native_text_chars, pm.vector_drawing_count,
                           pm.embedded_image_area_ratio, pm.text_column_count,
                           pm.orientation_angle, pm.mixed_native_image,
                           pm.has_table_signals,
                           pm.selected_tool, pm.escalated_to_vlm,
                           pm.ink_coverage_ratio, pm.extracted_bbox_coverage,
                           pm.confidence, pm.status
                    FROM page_manifest pm
                    JOIN sources s ON s.source_id = pm.source_id
                    WHERE pm.source_id = ANY(%s::uuid[])
                    ORDER BY s.attachment_filename, pm.physical_page_num
                    """,
                    (source_ids,),
                ).fetchall()
                manifest_rows = [
                    {**r, "source_id": str(r["source_id"])}
                    for r in pm_rows
                ]

            profiler_counts: dict[str, int] = {}
            router_tool_counts: dict[str, int] = {}
            status_counts: dict[str, int] = {}
            escalated_count = 0
            for pm in manifest_rows:
                pt = str(pm["page_type"])
                profiler_counts[pt] = profiler_counts.get(pt, 0) + 1
                tool = str(pm["selected_tool"] or "unrouted")
                router_tool_counts[tool] = router_tool_counts.get(tool, 0) + 1
                st = str(pm["status"])
                status_counts[st] = status_counts.get(st, 0) + 1
                if pm["escalated_to_vlm"]:
                    escalated_count += 1

            chunk_row = conn.execute(
                """
                SELECT COUNT(*) AS stored_count,
                       COUNT(*) FILTER (WHERE embedding IS NOT NULL AND tsv IS NOT NULL AND token_count <= 420) AS indexed_count,
                       COALESCE(MAX(token_count), 0) AS max_token_count
                FROM chunks
                WHERE thread_id = %s
                """,
                (str(thread_id),),
            ).fetchone()

        return {
            "thread_id": str(thread_id),
            "thread_key": t_row["thread_key"],
            "subject": t_row["subject"],
            "sources": [
                {
                    **s,
                    "source_id": str(s["source_id"]),
                    "thread_id": str(s["thread_id"]) if s["thread_id"] else None,
                    "attached_by_message_id": str(s["attached_by_message_id"]) if s["attached_by_message_id"] else None,
                    "created_at": s["created_at"].isoformat() if s["created_at"] else None,
                }
                for s in sources
            ],
            "scan_receipts": scan_receipts,
            "page_profiler_counts": profiler_counts,
            "extraction_router_tool_counts": router_tool_counts,
            "page_status_counts": status_counts,
            "escalated_to_vlm_count": escalated_count,
            "page_manifest": manifest_rows,
            "chunk_parity": {
                "stored_count": int(chunk_row["stored_count"]),
                "indexed_count": int(chunk_row["indexed_count"]),
                "max_token_count": int(chunk_row["max_token_count"]),
                "parity_ok": int(chunk_row["stored_count"]) == int(chunk_row["indexed_count"]),
            },
        }

    @application.get("/api/threads/{thread_id}/directives")
    def api_thread_directives(request: Request, thread_id: UUID) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(thread_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            msgs = get_thread_messages(conn, thread_id)
            if not msgs:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            resolver = ThreadResolver(settings=cfg)
            resolution = resolver.resolve_thread(conn, thread_id=thread_id)
            conn.commit()

        return {
            "thread_id": str(thread_id),
            "messages": [
                {
                    "message_id": str(m["message_id"]),
                    "sequence_num": int(m["sequence_num"]),
                    "rfc_message_id": m["rfc_message_id"],
                    "in_reply_to": m["in_reply_to"],
                    "sender": m["sender"],
                    "recipients": m["recipients"],
                    "subject": m["subject"],
                    "sent_at_utc": m["sent_at_utc"].isoformat() if m["sent_at_utc"] else None,
                    "body_text": m["body_text"],
                }
                for m in msgs
            ],
            "resolution": resolution.model_dump(mode="json"),
        }

    @application.post("/api/threads/{thread_id}/answer-all")
    def api_answer_all(request: Request, thread_id: UUID, use_reranker: bool = True) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(thread_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            msgs = get_thread_messages(conn, thread_id)
            if not msgs:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            sources = get_thread_sources(conn, thread_id)
            primary_sid = next(
                (UUID(str(s["source_id"])) for s in sources if s["status"] != "quarantined"),
                None,
            )
            tel = TelemetryLogger(conn=conn)
            retriever = HybridRetriever(settings=cfg, telemetry=tel, use_reranker=use_reranker)
            qa = QAPipeline(settings=cfg, telemetry=tel, retriever=retriever)
            answers = qa.answer_all_email_questions(conn, thread_id=thread_id, source_id=primary_sid)
            conn.commit()
            enriched = [_enrich_answer(conn, a).model_dump(mode="json") for a in answers]

        return {"thread_id": str(thread_id), "count": len(enriched), "answers": enriched}

    @application.post("/api/ask", response_model=EnrichedAnswerResponse)
    def api_ask(request: Request, req: AskRequest) -> EnrichedAnswerResponse:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(req.thread_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread {req.thread_id} not found")
            msgs = get_thread_messages(conn, req.thread_id)
            if not msgs:
                raise HTTPException(status_code=404, detail=f"Thread {req.thread_id} not found")
            sources = get_thread_sources(conn, req.thread_id)
            primary_sid = next(
                (UUID(str(s["source_id"])) for s in sources if s["status"] != "quarantined"),
                None,
            )
            tel = TelemetryLogger(conn=conn)
            retriever = HybridRetriever(settings=cfg, telemetry=tel, use_reranker=req.use_reranker)
            qa = QAPipeline(settings=cfg, telemetry=tel, retriever=retriever)
            ans = qa.answer_question(
                conn,
                req.question_text,
                thread_id=req.thread_id,
                source_id=primary_sid,
                origin="ad_hoc",
            )
            conn.commit()
            return _enrich_answer(conn, ans)

    @application.post("/api/threads/{thread_id}/verify-readback")
    def api_verify_readback(request: Request, thread_id: UUID) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(thread_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            msgs = get_thread_messages(conn, thread_id)
            if not msgs:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            report = verify_readback(conn, thread_id)
        return report.model_dump(mode="json")

    @application.get("/api/threads/{thread_id}/telemetry")
    def api_thread_telemetry(request: Request, thread_id: UUID) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = %s AND tenant_id = %s",
                (str(thread_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            sources = get_thread_sources(conn, thread_id)
            source_ids = [str(s["source_id"]) for s in sources]
            if not source_ids:
                return {
                    "thread_id": str(thread_id),
                    "stages": [],
                    "totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0, "estimated_cost_usd": "0.000000"},
                }
            rows = conn.execute(
                """
                SELECT stage, provider, model,
                       SUM(call_count) AS total_calls,
                       SUM(input_tokens) AS total_input_tokens,
                       SUM(output_tokens) AS total_output_tokens,
                       SUM(latency_ms) AS total_latency_ms,
                       SUM(estimated_cost_usd) AS total_cost_usd
                FROM ai_call_logs
                WHERE source_id = ANY(%s::uuid[])
                GROUP BY stage, provider, model
                ORDER BY stage, provider, model
                """,
                (source_ids,),
            ).fetchall()

        stages = [
            {
                "stage": r["stage"],
                "provider": r["provider"],
                "model": r["model"],
                "calls": int(r["total_calls"] or 0),
                "input_tokens": int(r["total_input_tokens"] or 0),
                "output_tokens": int(r["total_output_tokens"] or 0),
                "latency_ms": int(r["total_latency_ms"] or 0),
                "estimated_cost_usd": f"{float(r['total_cost_usd'] or 0.0):.6f}",
            }
            for r in rows
        ]
        totals = {
            "calls": sum(s["calls"] for s in stages),
            "input_tokens": sum(s["input_tokens"] for s in stages),
            "output_tokens": sum(s["output_tokens"] for s in stages),
            "latency_ms": sum(s["latency_ms"] for s in stages),
            "estimated_cost_usd": f"{sum(float(s['estimated_cost_usd']) for s in stages):.6f}",
        }
        return {"thread_id": str(thread_id), "stages": stages, "totals": totals}

    @application.get("/api/sources/{source_id}/pages/{page_num}/image")
    def api_source_page_image(request: Request, source_id: UUID, page_num: int) -> Response:
        if page_num < 1:
            raise HTTPException(status_code=400, detail="page_num must be >= 1")
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            src_row = conn.execute(
                """
                SELECT source_id, sha256, raw_bytes_path, physical_page_count, attachment_filename
                FROM sources
                WHERE source_id = %s AND tenant_id = %s
                """,
                (str(source_id), str(tenant.tenant_id)),
            ).fetchone()
            if src_row is None:
                raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
            if src_row["physical_page_count"] and page_num > int(src_row["physical_page_count"]):
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_num} exceeds document page count ({src_row['physical_page_count']})",
                )
            pm_row = conn.execute(
                """
                SELECT selected_tool, orientation_angle
                FROM page_manifest
                WHERE source_id = %s AND physical_page_num = %s
                """,
                (str(source_id), page_num),
            ).fetchone()
            unit_rows = conn.execute(
                """
                SELECT eu.bbox_json
                FROM extracted_units eu
                LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
                WHERE eu.source_id = %s AND eu.physical_page_num = %s
                  AND eu.bbox_json IS NOT NULL
                  AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
                LIMIT 10
                """,
                (str(source_id), page_num),
            ).fetchall()

        png_bytes, img_w, img_h = _render_source_page_png(
            cfg,
            source_row=src_row,
            page_num=page_num,
            selected_tool=pm_row["selected_tool"] if pm_row else None,
            orientation_angle=int(pm_row["orientation_angle"]) if pm_row else 0,
            unit_bboxes=[r["bbox_json"] for r in unit_rows if r["bbox_json"]],
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Image-Width": str(img_w),
                "X-Image-Height": str(img_h),
                "Cache-Control": "no-store",
            },
        )

    @application.get("/api/sources/{source_id}/pages/{page_num}/inspect")
    def api_source_page_inspect(request: Request, source_id: UUID, page_num: int) -> dict[str, Any]:
        if page_num < 1:
            raise HTTPException(status_code=400, detail="page_num must be >= 1")
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            src_row = conn.execute(
                """
                SELECT source_id, thread_id, attachment_filename, physical_page_count, sha256, status
                FROM sources
                WHERE source_id = %s AND tenant_id = %s
                """,
                (str(source_id), str(tenant.tenant_id)),
            ).fetchone()
            if src_row is None:
                raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
            if src_row["physical_page_count"] and page_num > int(src_row["physical_page_count"]):
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_num} exceeds document page count ({src_row['physical_page_count']})",
                )

            pm_row = conn.execute(
                """
                SELECT physical_page_num, page_type, native_text_chars, vector_drawing_count,
                       embedded_image_area_ratio, text_column_count, orientation_angle,
                       mixed_native_image, has_table_signals, selected_tool, escalated_to_vlm,
                       ink_coverage_ratio, extracted_bbox_coverage, confidence, status, current_run_id
                FROM page_manifest
                WHERE source_id = %s AND physical_page_num = %s
                """,
                (str(source_id), page_num),
            ).fetchone()

            unit_rows = conn.execute(
                """
                SELECT eu.unit_id, eu.unit_type, eu.heading_path, eu.content_text,
                       eu.bbox_json, eu.confidence, eu.extractor
                FROM extracted_units eu
                LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
                WHERE eu.source_id = %s AND eu.physical_page_num = %s
                  AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
                """,
                (str(source_id), page_num),
            ).fetchall()

            table_rows = conn.execute(
                """
                SELECT st.table_id, st.table_title, st.flattened_headers, st.rows_json,
                       st.markdown_text, st.detected_unit, st.row_count, st.col_count,
                       st.integrity_status, st.bbox_json, st.confidence, st.extractor,
                       st.logical_table_id
                FROM structured_tables st
                LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
                WHERE st.source_id = %s AND st.physical_page_num = %s
                  AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
                ORDER BY st.table_id
                """,
                (str(source_id), page_num),
            ).fetchall()

            chunk_rows = conn.execute(
                """
                SELECT chunk_id, chunk_type, parent_table_id, token_count, content_text,
                       metadata_json,
                       (embedding IS NOT NULL) AS has_embedding,
                       (tsv IS NOT NULL) AS has_tsv
                FROM chunks
                WHERE source_id = %s AND physical_page_num = %s
                ORDER BY chunk_type, chunk_id
                """,
                (str(source_id), page_num),
            ).fetchall()

        unit_box_by_id: dict[str, dict[str, Any]] = {}
        units_out: list[dict[str, Any]] = []
        for u in unit_rows:
            uid_str = str(u["unit_id"])
            norm = _normalize_bbox(u["bbox_json"])
            if norm is not None:
                unit_box_by_id[uid_str] = norm
            units_out.append(
                {
                    "unit_id": uid_str,
                    "unit_type": u["unit_type"],
                    "heading_path": u["heading_path"],
                    "content_text": u["content_text"],
                    "confidence": u["confidence"],
                    "extractor": u["extractor"],
                    "bbox_json": u["bbox_json"],
                    "norm_box": norm,
                }
            )
        units_out.sort(
            key=lambda item: (
                item["norm_box"]["y0"] if item["norm_box"] else 999.0,
                item["norm_box"]["x0"] if item["norm_box"] else 999.0,
                item["unit_id"],
            )
        )

        selected_tool = pm_row["selected_tool"] if pm_row else None
        table_box_by_id: dict[str, dict[str, Any]] = {}
        missing_box_rows: list[dict[str, Any]] = []
        for t in table_rows:
            tid_str = str(t["table_id"])
            db_norm = _normalize_bbox(t.get("bbox_json"))
            if db_norm is not None:
                table_box_by_id[tid_str] = db_norm
            else:
                missing_box_rows.append(t)

        if missing_box_rows:
            table_box_by_id.update(
                _resolve_cached_table_bboxes(
                    cfg.extraction_cache_dir,
                    page_num,
                    missing_box_rows,
                    selected_tool,
                )
            )
        tables_out: list[dict[str, Any]] = []
        for t in table_rows:
            tid_str = str(t["table_id"])
            norm_box = table_box_by_id.get(tid_str)
            tables_out.append(
                {
                    "table_id": tid_str,
                    "table_title": t["table_title"],
                    "flattened_headers": t["flattened_headers"] or [],
                    "rows_json": t["rows_json"] or [],
                    "markdown_text": t["markdown_text"],
                    "detected_unit": t["detected_unit"],
                    "row_count": int(t["row_count"] or 0),
                    "col_count": int(t["col_count"] or 0),
                    "integrity_status": t["integrity_status"],
                    "confidence": t.get("confidence"),
                    "extractor": t.get("extractor"),
                    "logical_table_id": str(t["logical_table_id"]) if t.get("logical_table_id") else None,
                    "bbox_json": t.get("bbox_json"),
                    "norm_box": norm_box,
                }
            )
        tables_out.sort(
            key=lambda item: (
                item["norm_box"]["y0"] if item["norm_box"] else 999.0,
                item["norm_box"]["x0"] if item["norm_box"] else 999.0,
                item["table_id"],
            )
        )

        chunks_out: list[dict[str, Any]] = []
        for c in chunk_rows:
            meta = c["metadata_json"] if isinstance(c["metadata_json"], dict) else {}
            raw_uids = meta.get("unit_ids") if isinstance(meta.get("unit_ids"), list) else []
            linked_uids = [str(uid) for uid in raw_uids]
            if not linked_uids and meta.get("unit_id"):
                linked_uids = [str(meta["unit_id"])]
            ptid = str(c["parent_table_id"]) if c["parent_table_id"] else None
            boxes: list[dict[str, Any]] = []
            for uid_str in linked_uids:
                b = unit_box_by_id.get(uid_str)
                if b is not None:
                    boxes.append({**b, "ref_id": uid_str})
            if ptid and ptid in table_box_by_id:
                boxes.append({**table_box_by_id[ptid], "ref_id": ptid})
            chunks_out.append(
                {
                    "chunk_id": str(c["chunk_id"]),
                    "chunk_type": c["chunk_type"],
                    "parent_table_id": ptid,
                    "token_count": int(c["token_count"] or 0),
                    "content_text": c["content_text"],
                    "has_embedding": bool(c["has_embedding"]),
                    "has_tsv": bool(c["has_tsv"]),
                    "metadata_json": meta,
                    "linked_unit_ids": linked_uids,
                    "norm_boxes": boxes,
                }
            )
        chunks_out.sort(
            key=lambda item: (
                item["norm_boxes"][0]["y0"] if item["norm_boxes"] else 999.0,
                item["norm_boxes"][0]["x0"] if item["norm_boxes"] else 999.0,
                item["chunk_id"],
            )
        )

        pm_out = dict(pm_row) if pm_row else None
        if pm_out is not None and pm_out.get("current_run_id") is not None:
            pm_out["current_run_id"] = str(pm_out["current_run_id"])

        return {
            "source": {
                "source_id": str(src_row["source_id"]),
                "thread_id": str(src_row["thread_id"]) if src_row["thread_id"] else None,
                "attachment_filename": src_row["attachment_filename"],
                "physical_page_count": int(src_row["physical_page_count"] or 0),
                "sha256": src_row["sha256"],
                "status": src_row["status"],
            },
            "page_manifest": pm_out,
            "extracted_units": units_out,
            "structured_tables": tables_out,
            "stored_chunks": chunks_out,
        }

    @application.get("/api/v1/sources/{source_id}/pages/{page_num}/versions")
    def api_source_page_versions(request: Request, source_id: UUID, page_num: int) -> dict[str, Any]:
        if page_num < 1:
            raise HTTPException(status_code=400, detail="page_num must be >= 1")
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            src_row = conn.execute(
                "SELECT source_id, physical_page_count FROM sources WHERE source_id = %s AND tenant_id = %s",
                (str(source_id), str(tenant.tenant_id)),
            ).fetchone()
            if src_row is None:
                raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
            versions = list_page_extraction_runs(conn, source_id, page_num)
            findings = conn.execute(
                """
                SELECT finding_id, run_id, finding_code, severity, message, details_json, resolved, created_at
                FROM validation_findings
                WHERE source_id = %s AND physical_page_num = %s
                ORDER BY created_at DESC
                """,
                (str(source_id), page_num),
            ).fetchall()
        return {
            "source_id": str(source_id),
            "physical_page_num": page_num,
            "versions": versions,
            "validation_findings": [
                {
                    "finding_id": str(f["finding_id"]),
                    "run_id": str(f["run_id"]) if f.get("run_id") else None,
                    "finding_code": f["finding_code"],
                    "severity": f["severity"],
                    "message": f["message"],
                    "details_json": f["details_json"],
                    "resolved": bool(f["resolved"]),
                    "created_at": f["created_at"].isoformat() if f.get("created_at") else None,
                }
                for f in findings
            ],
        }

    @application.post("/api/v1/sources/{source_id}/pages/{page_num}/rollback")
    def api_source_page_rollback(
        request: Request,
        source_id: UUID,
        page_num: int,
        req: RollbackExtractionRequest,
    ) -> dict[str, Any]:
        if page_num < 1:
            raise HTTPException(status_code=400, detail="page_num must be >= 1")
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            if conn.execute(
                "SELECT 1 FROM sources WHERE source_id = %s AND tenant_id = %s",
                (str(source_id), str(tenant.tenant_id)),
            ).fetchone() is None:
                raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
            tel = TelemetryLogger(conn=conn)
            try:
                result = rollback_page_extraction_run(
                    conn,
                    source_id,
                    page_num,
                    req.run_id,
                    settings=cfg,
                    telemetry=tel,
                )
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            record_audit_log(
                conn,
                tenant_id=tenant.tenant_id,
                actor=tenant.actor,
                action="extraction_rollback",
                resource_type="page_manifest",
                resource_id=f"{source_id}:{page_num}",
                status_code=200,
                details={"restored_run_id": str(req.run_id), "version_num": result.get("version_num")},
            )
            conn.commit()
        return result

    @application.get("/api/v1/audit-logs")
    def api_v1_audit_logs(request: Request, limit: int = 50) -> dict[str, Any]:
        tenant = _req_tenant(request)
        bounded_limit = max(1, min(200, int(limit)))
        with pooled_connection(cfg) as conn:
            rows = conn.execute(
                """
                SELECT audit_id, tenant_id, request_id, actor, action,
                       resource_type, resource_id, status_code, details_json, created_at
                FROM audit_logs
                WHERE tenant_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (str(tenant.tenant_id), bounded_limit),
            ).fetchall()
        return {
            "tenant_id": str(tenant.tenant_id),
            "logs": [
                {
                    "audit_id": str(r["audit_id"]),
                    "tenant_id": str(r["tenant_id"]),
                    "request_id": r["request_id"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "resource_type": r["resource_type"],
                    "resource_id": r["resource_id"],
                    "status_code": int(r["status_code"]),
                    "details": r["details_json"] or {},
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ],
        }

    @application.get("/api/v1/sources/{source_id}/logical-tables")
    def api_source_logical_tables(request: Request, source_id: UUID) -> dict[str, Any]:
        tenant = _req_tenant(request)
        with pooled_connection(cfg) as conn:
            src_row = conn.execute(
                "SELECT source_id, attachment_filename FROM sources WHERE source_id = %s AND tenant_id = %s",
                (str(source_id), str(tenant.tenant_id)),
            ).fetchone()
            if src_row is None:
                raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
            logical = list_source_logical_tables(conn, source_id)
        return {
            "source_id": str(source_id),
            "attachment_filename": src_row["attachment_filename"],
            "count": len(logical),
            "multi_page_count": sum(1 for item in logical if item["segment_count"] > 1),
            "needs_review_count": sum(1 for item in logical if item["stitch_status"] == "needs_review"),
            "logical_tables": logical,
        }

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
