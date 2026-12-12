"""Step 5: FastAPI REST API + single-page Presentation UI serving."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import (
    IngestThreadSummary,
    get_thread_messages,
    get_thread_sources,
    ingest_eml_payloads,
    verify_readback,
)
from src.intake.malware_scanner import ClamAVUnavailableError
from src.qa.retriever import HybridRetriever
from src.qa.thread_resolver import ThreadResolver
from src.qa.verifier import QAPipeline, VerifiedAnswer
from src.telemetry import TelemetryLogger

UI_HTML_PATH = Path(__file__).with_name("ui") / "index.html"


class AskRequest(BaseModel):
    """Ad-hoc question payload for POST /api/ask."""

    thread_id: UUID
    question_text: str = Field(min_length=1)
    use_reranker: bool = True


class CitedEvidenceSnippet(BaseModel):
    """Source chunk + optional parent table markdown surfaced for UI display."""

    chunk_id: UUID
    chunk_type: str
    attachment_filename: str | None = None
    physical_page_num: int | None = None
    content_text: str
    parent_table_markdown: str | None = None


class EnrichedAnswerResponse(BaseModel):
    """Verified or UNSUPPORTED answer with expanded evidence snippets."""

    answer: VerifiedAnswer
    evidence: list[CitedEvidenceSnippet] = Field(default_factory=list)


def _enrich_answer(conn: Any, ans: VerifiedAnswer) -> EnrichedAnswerResponse:
    if not ans.cited_chunk_ids:
        return EnrichedAnswerResponse(answer=ans, evidence=[])

    cids = [str(cid) for cid in ans.cited_chunk_ids]
    rows = conn.execute(
        """
        SELECT c.chunk_id, c.chunk_type, c.physical_page_num, c.content_text,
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

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg.ensure_directories()
        try:
            apply_schema(settings=cfg)
        except Exception:
            # Allow app creation even if DB boots concurrently; endpoints handle DB errors cleanly.
            pass
        yield

    application = FastAPI(
        title="Autonomous Email-to-Answer Intelligence Subsystem",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse)
    def serve_ui() -> Any:
        if not UI_HTML_PATH.exists():
            return HTMLResponse("<h1>Presentation UI not yet built</h1>", status_code=200)
        return FileResponse(UI_HTML_PATH, media_type="text/html")

    @application.post("/api/ingest", response_model=IngestThreadSummary)
    async def api_ingest(files: list[UploadFile] = File(...)) -> IngestThreadSummary:
        payloads: list[tuple[str, bytes]] = []
        for f in files:
            raw = await f.read()
            payloads.append((f.filename or "upload.eml", raw))
        if not payloads:
            raise HTTPException(status_code=400, detail="No .eml files uploaded")

        try:
            with get_connection(cfg) as conn:
                summary = ingest_eml_payloads(conn, payloads, settings=cfg)
                conn.commit()
                return summary
        except ClamAVUnavailableError as exc:
            raise HTTPException(status_code=503, detail=f"ClamAV fail-closed: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/threads")
    def api_list_threads() -> dict[str, Any]:
        with get_connection(cfg) as conn:
            rows = conn.execute(
                """
                SELECT t.thread_id, t.thread_key, t.subject, t.created_at,
                       (SELECT COUNT(*) FROM email_messages m WHERE m.thread_id = t.thread_id) AS message_count,
                       (SELECT COUNT(*) FROM sources s WHERE s.thread_id = t.thread_id) AS source_count,
                       (SELECT COUNT(*) FROM answers a WHERE a.thread_id = t.thread_id) AS answer_count
                FROM threads t
                ORDER BY t.created_at DESC
                """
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
    def api_thread_status(thread_id: UUID) -> dict[str, Any]:
        with get_connection(cfg) as conn:
            t_row = conn.execute(
                "SELECT thread_id, thread_key, subject, created_at FROM threads WHERE thread_id = %s",
                (str(thread_id),),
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
    def api_thread_directives(thread_id: UUID) -> dict[str, Any]:
        with get_connection(cfg) as conn:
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
    def api_answer_all(thread_id: UUID, use_reranker: bool = True) -> dict[str, Any]:
        with get_connection(cfg) as conn:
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
    def api_ask(req: AskRequest) -> EnrichedAnswerResponse:
        with get_connection(cfg) as conn:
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
    def api_verify_readback(thread_id: UUID) -> dict[str, Any]:
        with get_connection(cfg) as conn:
            msgs = get_thread_messages(conn, thread_id)
            if not msgs:
                raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
            report = verify_readback(conn, thread_id)
        return report.model_dump(mode="json")

    @application.get("/api/threads/{thread_id}/telemetry")
    def api_thread_telemetry(thread_id: UUID) -> dict[str, Any]:
        with get_connection(cfg) as conn:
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

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
