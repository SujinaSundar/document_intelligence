"""ACID PostgreSQL persistence helpers for threads, sources, email messages, and readback."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import UUID, uuid4

import psycopg
import pymupdf
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.completeness import (
    detect_table_or_chart_anomalies,
    evaluate_page_completeness,
)
from src.extraction.extractors.docling_ext import MODE_FAST, MODE_TABLE
from src.extraction.extractors.vision_llm import VisionLLMExtractor, VisionLLMUnavailableError
from src.extraction.page_profiler import PageProfiler
from src.extraction.router import (
    ExtractionCache,
    ExtractionRouter,
    RoutedPageResult,
    auto_deskew_png,
    align_vision_boxes_to_ocr, fill_vision_gaps_from_ocr,
)
from src.extraction.table_stitcher import StitchReport, stitch_source_tables
from src.indexing.references import build_source_references
from src.indexing.chunker import BGEChunker, ChunkRecord
from src.indexing.embedder import BGEEmbedder
from src.intake.email_parser import (
    ExtractedAttachment,
    ParsedEmailMessage,
    ParsedEmailThread,
    _sort_messages_chronologically,
    parse_eml_bytes,
)
from src.intake.malware_scanner import (
    ClamAVScanner,
    MalwareDetectedError,
    MalwareScanError,
    ScanReceipt,
    persist_clean_attachment,
)
from src.security import DEFAULT_TENANT_ID, validate_pdf_payload
from src.telemetry import TelemetryLogger


def _message_content_hash(msg: ParsedEmailMessage) -> str:
    dt_key = msg.sent_at_utc.astimezone(timezone.utc).isoformat() if msg.sent_at_utc else ""
    body_norm = re.sub(r"\s+", " ", msg.body_text.strip())
    raw = f"{msg.sender.strip().lower()}|{dt_key}|{body_norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_or_create_thread(
    conn: psycopg.Connection,
    thread: ParsedEmailThread,
) -> UUID:
    """Find an existing thread_id via thread_key or RFC IDs, or create a new thread row."""
    thread_key = thread.thread_key or f"eml:{thread.email_filename}"
    row = conn.execute(
        "SELECT thread_id FROM threads WHERE thread_key = %s",
        (thread_key,),
    ).fetchone()
    if row is not None:
        return UUID(str(row["thread_id"]))

    # Secondary check: match any referenced/parent RFC Message-ID already stored in email_messages
    candidate_ids: list[str] = []
    for msg in thread.messages:
        if msg.rfc_message_id:
            candidate_ids.append(msg.rfc_message_id)
        if msg.in_reply_to:
            candidate_ids.append(msg.in_reply_to)
        candidate_ids.extend(msg.references)

    unique_ids = [cid for cid in dict.fromkeys(candidate_ids) if cid]
    if unique_ids:
        existing = conn.execute(
            """
            SELECT thread_id FROM email_messages
            WHERE thread_id IS NOT NULL
              AND (rfc_message_id = ANY(%s) OR in_reply_to = ANY(%s))
            LIMIT 1
            """,
            (unique_ids, unique_ids),
        ).fetchone()
        if existing is not None:
            return UUID(str(existing["thread_id"]))

    thread_id = uuid4()
    conn.execute(
        """
        INSERT INTO threads (thread_id, thread_key, subject)
        VALUES (%s, %s, %s)
        """,
        (str(thread_id), thread_key, thread.subject),
    )
    return thread_id


def upsert_thread_messages(
    conn: psycopg.Connection,
    thread_id: UUID,
    messages: list[ParsedEmailMessage],
    *,
    source_id: UUID | None = None,
) -> dict[str, UUID]:
    """Merge messages into a thread in chronological UTC order, preserving existing message_ids."""
    existing_rows = conn.execute(
        """
        SELECT message_id, rfc_message_id, in_reply_to, references_json,
               sender, recipients, subject, sent_at_utc, sequence_num, body_text, content_hash
        FROM email_messages
        WHERE thread_id = %s
        ORDER BY sequence_num
        """,
        (str(thread_id),),
    ).fetchall()

    rfc_to_msg_id: dict[str, UUID] = {}
    hash_to_msg_id: dict[str, UUID] = {}
    combined_entries: list[tuple[UUID, ParsedEmailMessage, str]] = []

    for row in existing_rows:
        mid = UUID(str(row["message_id"]))
        parsed = ParsedEmailMessage(
            rfc_message_id=row["rfc_message_id"],
            in_reply_to=row["in_reply_to"],
            references=list(row["references_json"] or []),
            sender=row["sender"] or "",
            recipients=list(row["recipients"] or []),
            subject=row["subject"] or "",
            sent_at_utc=row["sent_at_utc"],
            sequence_num=row["sequence_num"],
            body_text=row["body_text"] or "",
        )
        chash = row["content_hash"] or _message_content_hash(parsed)
        if parsed.rfc_message_id:
            rfc_to_msg_id[parsed.rfc_message_id] = mid
        hash_to_msg_id[chash] = mid
        combined_entries.append((mid, parsed, chash))

    new_msg_ids: set[UUID] = set()
    for msg in messages:
        chash = _message_content_hash(msg)
        if msg.rfc_message_id and msg.rfc_message_id in rfc_to_msg_id:
            continue
        if chash in hash_to_msg_id:
            if msg.rfc_message_id:
                rfc_to_msg_id[msg.rfc_message_id] = hash_to_msg_id[chash]
            continue
        mid = uuid4()
        new_msg_ids.add(mid)
        if msg.rfc_message_id:
            rfc_to_msg_id[msg.rfc_message_id] = mid
        hash_to_msg_id[chash] = mid
        combined_entries.append((mid, msg, chash))

    # Re-sort entire thread chronologically and assign 1..N sequence numbers
    ordered = _sort_messages_chronologically([entry[1] for entry in combined_entries])
    msg_to_entry: dict[tuple[str | None, str], tuple[UUID, str]] = {}
    for mid, parsed, chash in combined_entries:
        msg_to_entry[(parsed.rfc_message_id, chash)] = (mid, chash)

    # Shift existing sequence numbers temporarily to avoid unique-index collision on re-ordering
    if existing_rows:
        conn.execute(
            "UPDATE email_messages SET sequence_num = sequence_num + 100000 WHERE thread_id = %s",
            (str(thread_id),),
        )

    for msg in ordered:
        chash = _message_content_hash(msg)
        mid, _ = msg_to_entry[(msg.rfc_message_id, chash)]
        if mid in new_msg_ids:
            conn.execute(
                """
                INSERT INTO email_messages (
                    message_id, thread_id, source_id, rfc_message_id, in_reply_to,
                    references_json, sender, recipients, subject, sent_at_utc,
                    sequence_num, body_text, content_hash
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s, %s, %s, %s)
                """,
                (
                    str(mid),
                    str(thread_id),
                    str(source_id) if source_id else None,
                    msg.rfc_message_id,
                    msg.in_reply_to,
                    json.dumps(msg.references),
                    msg.sender,
                    json.dumps(msg.recipients),
                    msg.subject,
                    msg.sent_at_utc,
                    msg.sequence_num,
                    msg.body_text,
                    chash,
                ),
            )
        else:
            conn.execute(
                "UPDATE email_messages SET sequence_num = %s WHERE message_id = %s",
                (msg.sequence_num, str(mid)),
            )

    return rfc_to_msg_id


def create_source_record(
    conn: psycopg.Connection,
    *,
    thread: ParsedEmailThread,
    attachment: ExtractedAttachment,
    raw_bytes_path: str = "",
    status: str = "scanning",
    thread_id: UUID | None = None,
    attached_by_message_id: UUID | None = None,
) -> UUID:
    """Insert a source record for an email PDF attachment and return its UUID."""
    source_id = uuid4()
    conn.execute(
        """
        INSERT INTO sources (
            source_id, thread_id, attached_by_message_id, attached_by_rfc_message_id,
            email_filename, subject, attachment_filename,
            raw_bytes_path, sha256, byte_size, physical_page_count, status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 0, %s)
        """,
        (
            str(source_id),
            str(thread_id) if thread_id else None,
            str(attached_by_message_id) if attached_by_message_id else None,
            attachment.origin_rfc_message_id,
            thread.email_filename,
            thread.subject,
            attachment.filename,
            raw_bytes_path,
            attachment.sha256,
            attachment.byte_size,
            status,
        ),
    )
    return source_id


def update_source_record(
    conn: psycopg.Connection,
    source_id: UUID,
    *,
    raw_bytes_path: str | None = None,
    status: str | None = None,
    thread_id: UUID | None = None,
    attached_by_message_id: UUID | None = None,
) -> None:
    """Update mutable metadata fields on an existing source row."""
    updates: list[str] = []
    params: list[Any] = []
    if raw_bytes_path is not None:
        updates.append("raw_bytes_path = %s")
        params.append(raw_bytes_path)
    if status is not None:
        updates.append("status = %s")
        params.append(status)
    if thread_id is not None:
        updates.append("thread_id = %s")
        params.append(str(thread_id))
    if attached_by_message_id is not None:
        updates.append("attached_by_message_id = %s")
        params.append(str(attached_by_message_id))
    if not updates:
        return
    params.append(str(source_id))
    conn.execute(
        f"UPDATE sources SET {', '.join(updates)} WHERE source_id = %s",
        tuple(params),
    )


def save_email_messages(
    conn: psycopg.Connection,
    source_id: UUID,
    messages: list[ParsedEmailMessage],
    *,
    thread_id: UUID | None = None,
) -> list[UUID]:
    """Persist chronologically ordered email messages for a source (and optional thread)."""
    inserted_ids: list[UUID] = []
    for msg in messages:
        msg_id = uuid4()
        chash = _message_content_hash(msg)
        conn.execute(
            """
            INSERT INTO email_messages (
                message_id, thread_id, source_id, rfc_message_id, in_reply_to,
                references_json, sender, recipients, subject, sent_at_utc,
                sequence_num, body_text, content_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s, %s, %s, %s)
            """,
            (
                str(msg_id),
                str(thread_id) if thread_id else None,
                str(source_id),
                msg.rfc_message_id,
                msg.in_reply_to,
                json.dumps(msg.references),
                msg.sender,
                json.dumps(msg.recipients),
                msg.subject,
                msg.sent_at_utc,
                msg.sequence_num,
                msg.body_text,
                chash,
            ),
        )
        inserted_ids.append(msg_id)
    return inserted_ids


def get_thread_messages(conn: psycopg.Connection, thread_id: UUID) -> list[dict[str, Any]]:
    """Fetch all messages in a thread ordered chronologically."""
    return conn.execute(
        """
        SELECT message_id, thread_id, source_id, rfc_message_id, in_reply_to,
               references_json, sender, recipients, subject, sent_at_utc,
               sequence_num, body_text, parsed_directives_json
        FROM email_messages
        WHERE thread_id = %s
        ORDER BY sequence_num
        """,
        (str(thread_id),),
    ).fetchall()


def get_thread_sources(conn: psycopg.Connection, thread_id: UUID) -> list[dict[str, Any]]:
    """Fetch all PDF attachment sources belonging to a thread with their originating message."""
    return conn.execute(
        """
        SELECT s.source_id, s.thread_id, s.attached_by_message_id,
               s.attached_by_rfc_message_id, s.email_filename, s.subject,
               s.attachment_filename, s.raw_bytes_path, s.sha256, s.byte_size,
               s.physical_page_count, s.status, s.created_at
        FROM sources s
        WHERE s.thread_id = %s
        ORDER BY s.created_at, s.attachment_filename
        """,
        (str(thread_id),),
    ).fetchall()


class SourceReadbackReport(BaseModel):
    """Per-PDF integrity and parity verification result."""

    source_id: UUID
    attachment_filename: str
    disk_path: str
    expected_sha256: str
    actual_sha256: str | None = None
    sha256_match: bool
    physical_page_count: int
    manifest_page_count: int
    page_count_match: bool
    stored_chunk_count: int
    indexed_chunk_count: int
    chunk_parity_match: bool
    max_token_count: int = 0


class ReadbackReport(BaseModel):
    """Full thread/source post-persistence and post-restart verification report."""

    passed: bool
    thread_id: UUID | None = None
    source_reports: list[SourceReadbackReport] = Field(default_factory=list)
    email_chunk_count: int = 0
    stored_chunk_ids: set[str] = Field(default_factory=set)
    indexed_chunk_ids: set[str] = Field(default_factory=set)
    chunk_parity_match: bool = False
    max_token_count: int = 0
    errors: list[str] = Field(default_factory=list)


def _attach_cached_table_bboxes(
    cache_dir: Path,
    tables: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach bbox_json from Stage 2/3 disk cache to DB structured_tables rows when available."""
    if not tables or not cache_dir.exists():
        return tables

    needed_pages = {int(t["physical_page_num"]) for t in tables if not t.get("bbox_json")}
    if not needed_pages:
        return tables

    cached_by_page: dict[int, list[dict[str, Any]]] = {}
    for path in cache_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        pnum = payload.get("physical_page_num")
        if pnum is None or int(pnum) not in needed_pages:
            continue
        pnum_i = int(pnum)
        for c_tbl in payload.get("tables") or []:
            if isinstance(c_tbl, dict) and c_tbl.get("bbox_json"):
                cached_by_page.setdefault(pnum_i, []).append(c_tbl)

    enriched: list[dict[str, Any]] = []
    for tbl in tables:
        if tbl.get("bbox_json"):
            enriched.append(tbl)
            continue
        pnum_i = int(tbl["physical_page_num"])
        db_md = str(tbl.get("markdown_text") or "").strip()
        matched_box = None
        for c_tbl in cached_by_page.get(pnum_i, ()):
            c_md = str(c_tbl.get("markdown_text") or "").strip()
            if db_md and c_md and db_md == c_md:
                matched_box = c_tbl.get("bbox_json")
                break
        if matched_box is not None:
            enriched.append({**tbl, "bbox_json": matched_box})
        else:
            enriched.append(tbl)
    return enriched


def index_source(
    conn: psycopg.Connection,
    source_id: UUID,
    *,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
    chunker: BGEChunker | None = None,
    embedder: BGEEmbedder | None = None,
) -> list[ChunkRecord]:
    """Chunk extracted_units + structured_tables for one PDF source and index into pgvector/tsvector."""
    cfg = settings or get_settings()
    ch = chunker or BGEChunker(cfg)
    emb = embedder or BGEEmbedder(cfg, telemetry=telemetry)

    src = conn.execute(
        "SELECT source_id, thread_id, attachment_filename FROM sources WHERE source_id = %s",
        (str(source_id),),
    ).fetchone()
    if src is None:
        raise ValueError(f"Unknown source_id: {source_id}")
    thread_id = UUID(str(src["thread_id"])) if src["thread_id"] else None
    att_name = str(src["attachment_filename"] or "")

    stitch_source_tables(conn, source_id)

    units = conn.execute(
        """
        SELECT eu.unit_id, eu.physical_page_num, eu.unit_type, eu.heading_path,
               eu.content_text, eu.bbox_json, eu.extraction_run_id, eu.extractor
        FROM extracted_units eu
        LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
        WHERE eu.source_id = %s
          AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
        ORDER BY eu.physical_page_num, eu.unit_id
        """,
        (str(source_id),),
    ).fetchall()

    tables = conn.execute(
        """
        SELECT st.table_id, st.physical_page_num, st.table_title, st.flattened_headers,
               st.rows_json, st.markdown_text, st.detected_unit, st.bbox_json,
               st.extraction_run_id, st.logical_table_id,
               ts.segment_order, ts.inherited_heading_path
        FROM structured_tables st
        LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
        LEFT JOIN table_segments ts ON ts.table_id = st.table_id
        WHERE st.source_id = %s
          AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
        ORDER BY st.physical_page_num, st.table_id
        """,
        (str(source_id),),
    ).fetchall()
    tables_with_boxes = _attach_cached_table_bboxes(cfg.extraction_cache_dir, tables)

    unit_chunks = ch.chunk_extracted_units(
        units,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
    )
    table_chunks = ch.chunk_structured_tables(
        tables_with_boxes,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
        units=units,
    )
    all_chunks = [*unit_chunks, *table_chunks]
    emb.index_chunks(conn, all_chunks, source_id=source_id, thread_id=thread_id, replace_existing=True)
    build_source_references(conn, source_id)
    return all_chunks


def index_thread(
    conn: psycopg.Connection,
    thread_id: UUID,
    *,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
    chunker: BGEChunker | None = None,
    embedder: BGEEmbedder | None = None,
) -> list[ChunkRecord]:
    """Chunk and index all email_messages (source_id=NULL) and all PDF sources in a thread."""
    cfg = settings or get_settings()
    ch = chunker or BGEChunker(cfg)
    emb = embedder or BGEEmbedder(cfg, telemetry=telemetry)

    all_chunks: list[ChunkRecord] = []

    # 1. Email messages (thread_id set, source_id=NULL)
    messages = get_thread_messages(conn, thread_id)
    email_chunks = ch.chunk_email_messages(messages, thread_id=thread_id)
    emb.index_chunks(
        conn,
        email_chunks,
        source_id=None,
        thread_id=thread_id,
        replace_existing=True,
    )
    all_chunks.extend(email_chunks)

    # 2. All PDF sources belonging to this thread
    sources = get_thread_sources(conn, thread_id)
    for src in sources:
        sid = UUID(str(src["source_id"]))
        src_chunks = index_source(
            conn,
            sid,
            settings=cfg,
            telemetry=telemetry,
            chunker=ch,
            embedder=emb,
        )
        all_chunks.extend(src_chunks)

    return all_chunks


def verify_readback(
    conn: psycopg.Connection,
    thread_id: UUID | None = None,
    *,
    source_id: UUID | None = None,
    expected_chunk_ids: set[UUID] | set[str] | None = None,
) -> ReadbackReport:
    """Verify disk SHA-256, page_manifest count, and stored vs indexed chunk_id parity."""
    if thread_id is None and source_id is None:
        raise ValueError("Either thread_id or source_id must be provided to verify_readback")

    errors: list[str] = []
    if thread_id is not None:
        source_rows = get_thread_sources(conn, thread_id)
    else:
        source_rows = conn.execute(
            """
            SELECT s.source_id, s.thread_id, s.attached_by_message_id,
                   s.attached_by_rfc_message_id, s.email_filename, s.subject,
                   s.attachment_filename, s.raw_bytes_path, s.sha256, s.byte_size,
                   s.physical_page_count, s.status, s.created_at
            FROM sources s
            WHERE s.source_id = %s
            """,
            (str(source_id),),
        ).fetchall()
        if source_rows and source_rows[0]["thread_id"]:
            thread_id = UUID(str(source_rows[0]["thread_id"]))

    source_reports: list[SourceReadbackReport] = []
    all_stored_ids: set[str] = set()
    all_indexed_ids: set[str] = set()
    max_token_count = 0

    for src in source_rows:
        if str(src.get("status") or "") == "quarantined":
            continue
        sid = UUID(str(src["source_id"]))
        disk_path_str = str(src["raw_bytes_path"] or "")
        expected_sha = str(src["sha256"] or "")
        actual_sha: str | None = None
        sha_match = False

        p = Path(disk_path_str) if disk_path_str else None
        if p is not None and p.is_file():
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_match = actual_sha == expected_sha
        if not sha_match:
            errors.append(
                f"SHA-256 mismatch or missing file for source {sid} ({src['attachment_filename']}): "
                f"expected={expected_sha}, actual={actual_sha}, path={disk_path_str}"
            )

        phys_pages = int(src["physical_page_count"] or 0)
        manifest_cnt = int(
            conn.execute(
                "SELECT COUNT(*) AS cnt FROM page_manifest WHERE source_id = %s",
                (str(sid),),
            ).fetchone()["cnt"]
        )
        page_match = phys_pages > 0 and manifest_cnt == phys_pages
        if not page_match:
            errors.append(
                f"Page manifest count mismatch for source {sid}: "
                f"manifest={manifest_cnt}, physical_page_count={phys_pages}"
            )

        chunk_rows = conn.execute(
            """
            SELECT chunk_id, token_count,
                   (embedding IS NOT NULL AND tsv IS NOT NULL AND token_count <= 420) AS is_indexed
            FROM chunks
            WHERE source_id = %s
            """,
            (str(sid),),
        ).fetchall()
        src_stored = {str(r["chunk_id"]) for r in chunk_rows}
        src_indexed = {str(r["chunk_id"]) for r in chunk_rows if r["is_indexed"]}
        src_max_tok = max((int(r["token_count"]) for r in chunk_rows), default=0)
        max_token_count = max(max_token_count, src_max_tok)

        src_parity = src_stored == src_indexed
        if not src_parity:
            errors.append(
                f"Chunk index parity mismatch for source {sid}: "
                f"stored={len(src_stored)}, indexed={len(src_indexed)}"
            )

        all_stored_ids.update(src_stored)
        all_indexed_ids.update(src_indexed)

        source_reports.append(
            SourceReadbackReport(
                source_id=sid,
                attachment_filename=str(src["attachment_filename"]),
                disk_path=disk_path_str,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
                sha256_match=sha_match,
                physical_page_count=phys_pages,
                manifest_page_count=manifest_cnt,
                page_count_match=page_match,
                stored_chunk_count=len(src_stored),
                indexed_chunk_count=len(src_indexed),
                chunk_parity_match=src_parity,
                max_token_count=src_max_tok,
            )
        )

    email_chunk_count = 0
    if thread_id is not None:
        email_rows = conn.execute(
            """
            SELECT chunk_id, token_count,
                   (embedding IS NOT NULL AND tsv IS NOT NULL AND token_count <= 420) AS is_indexed
            FROM chunks
            WHERE thread_id = %s AND source_id IS NULL
            """,
            (str(thread_id),),
        ).fetchall()
        email_chunk_count = len(email_rows)
        email_stored = {str(r["chunk_id"]) for r in email_rows}
        email_indexed = {str(r["chunk_id"]) for r in email_rows if r["is_indexed"]}
        email_max_tok = max((int(r["token_count"]) for r in email_rows), default=0)
        max_token_count = max(max_token_count, email_max_tok)
        all_stored_ids.update(email_stored)
        all_indexed_ids.update(email_indexed)

    parity_match = (all_stored_ids == all_indexed_ids) and (len(all_stored_ids) > 0)
    if not all_stored_ids:
        errors.append("No chunks stored for thread/source")
    elif all_stored_ids != all_indexed_ids:
        errors.append(
            f"Overall chunk parity mismatch: stored={len(all_stored_ids)}, indexed={len(all_indexed_ids)}"
        )

    if expected_chunk_ids is not None:
        expected_strs = {str(cid) for cid in expected_chunk_ids}
        if all_stored_ids != expected_strs or all_indexed_ids != expected_strs:
            parity_match = False
            errors.append(
                f"Expected chunk ID parity mismatch: expected={len(expected_strs)}, "
                f"stored={len(all_stored_ids)}, indexed={len(all_indexed_ids)}"
            )

    if max_token_count > 420:
        errors.append(f"Token safety violation: max_token_count={max_token_count} > 420")

    passed = (
        len(errors) == 0
        and parity_match
        and all(r.sha256_match and r.page_count_match and r.chunk_parity_match for r in source_reports)
    )
    return ReadbackReport(
        passed=passed,
        thread_id=thread_id,
        source_reports=source_reports,
        email_chunk_count=email_chunk_count,
        stored_chunk_ids=all_stored_ids,
        indexed_chunk_ids=all_indexed_ids,
        chunk_parity_match=parity_match,
        max_token_count=max_token_count,
        errors=errors,
    )


class IngestedSourceSummary(BaseModel):
    """Per-PDF summary produced by ingest_eml_payloads."""

    source_id: UUID
    attachment_filename: str
    sha256: str
    scan_verdict: str
    signature: str | None = None
    quarantine_path: str | None = None
    physical_page_count: int = 0
    status: str


class IngestThreadSummary(BaseModel):
    """End-to-end R01-R05 + thread_resolver summary for an ingested thread."""

    thread_id: UUID
    thread_key: str
    subject: str
    message_count: int
    sources: list[IngestedSourceSummary] = Field(default_factory=list)
    quarantined_count: int = 0
    chunk_count: int = 0
    extracted_question_count: int = 0
    active_constraint_count: int = 0
    ambiguity_count: int = 0


def ingest_eml_payloads(
    conn: psycopg.Connection,
    eml_files: list[tuple[str, bytes]],
    *,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
    resolve_thread: bool = True,
    job_id: UUID | None = None,
    commit_per_page: bool = False,
    on_stage: Callable[[str, UUID | None, UUID | None, int, int], None] | None = None,
    on_page_checkpoint: Callable[[UUID, int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> IngestThreadSummary:
    """Ingest one or more .eml files into a thread: R01->R02->R03->extract->R04/R05->thread_resolver."""
    if not eml_files:
        raise ValueError("At least one .eml payload is required")

    cfg = settings or get_settings()
    cfg.ensure_directories()
    tel = telemetry or TelemetryLogger(conn=conn)
    if tel._conn is None:
        tel.bind_connection(conn)

    scanner = ClamAVScanner(settings=cfg, telemetry=tel)
    profiler = PageProfiler(settings=cfg, telemetry=tel)
    router = ExtractionRouter(settings=cfg, telemetry=tel)
    embedder = BGEEmbedder(settings=cfg, telemetry=tel)

    thread_id: UUID | None = None
    thread_key = ""
    subject = ""
    ingested_sources: list[IngestedSourceSummary] = []
    quarantined_count = 0
    total_pages_seen = 0
    processed_pages_done = 0

    for filename, raw_bytes in eml_files:
        parsed = parse_eml_bytes(raw_bytes, email_filename=filename)
        tid = resolve_or_create_thread(conn, parsed)
        if thread_id is None:
            thread_id = tid
            thread_key = parsed.thread_key
            subject = parsed.subject
        msg_map = upsert_thread_messages(conn, tid, parsed.messages)
        if commit_per_page:
            conn.commit()

        for att in parsed.attachments:
            if cancel_check is not None and cancel_check():
                from src.extraction.router import JobCancelledError

                raise JobCancelledError("Job cancelled before attachment processing")

            existing = conn.execute(
                """
                SELECT source_id, status, physical_page_count, raw_bytes_path
                FROM sources
                WHERE thread_id = %s AND sha256 = %s AND attachment_filename = %s
                LIMIT 1
                """,
                (str(tid), att.sha256, att.filename),
            ).fetchone()

            sid: UUID
            receipt: ScanReceipt | None = None
            resume_incomplete_source = False
            if existing is not None:
                sid = UUID(str(existing["source_id"]))
                receipt_row = conn.execute(
                    "SELECT receipt_id, engine_version, verdict, signature, quarantine_path, scanned_at FROM scan_receipts WHERE source_id = %s ORDER BY scanned_at DESC LIMIT 1",
                    (str(sid),),
                ).fetchone()
                verdict_str = str(receipt_row["verdict"]) if receipt_row else "CLEAN"
                old_path = str(existing["raw_bytes_path"] or "")
                if verdict_str == "CLEAN" and (not old_path or not Path(old_path).is_file()):
                    cfg.ensure_directories()
                    restored = cfg.raw_attachments_dir / f"{att.sha256}_{Path(att.filename).name}"
                    restored.write_bytes(att.raw_bytes)
                    update_source_record(conn, sid, raw_bytes_path=str(restored))
                    old_path = str(restored)

                if str(existing["status"]) in {"indexed", "quarantined"}:
                    p_cnt = int(existing["physical_page_count"] or 0)
                    total_pages_seen += p_cnt
                    processed_pages_done += p_cnt
                    ingested_sources.append(
                        IngestedSourceSummary(
                            source_id=sid,
                            attachment_filename=att.filename,
                            sha256=att.sha256,
                            scan_verdict=verdict_str,
                            signature=receipt_row["signature"] if receipt_row else None,
                            quarantine_path=receipt_row["quarantine_path"] if receipt_row else None,
                            physical_page_count=p_cnt,
                            status=str(existing["status"]),
                        )
                    )
                    continue

                resume_incomplete_source = True
                if receipt_row is not None and verdict_str == "CLEAN":
                    receipt = ScanReceipt(
                        receipt_id=UUID(str(receipt_row["receipt_id"])),
                        source_id=sid,
                        engine_version=str(receipt_row["engine_version"]),
                        verdict="CLEAN",
                        signature=receipt_row["signature"],
                        quarantine_path=receipt_row["quarantine_path"],
                        scanned_at=receipt_row["scanned_at"],
                    )
            else:
                sid = create_source_record(
                    conn,
                    thread=parsed,
                    attachment=att,
                    thread_id=tid,
                    attached_by_message_id=msg_map.get(att.origin_rfc_message_id or ""),
                    status="scanning",
                )

            if receipt is None:
                try:
                    receipt = scanner.scan_bytes(
                        att.raw_bytes,
                        filename=att.filename,
                        source_id=sid,
                        conn=conn,
                        raise_on_infected=True,
                    )
                except MalwareDetectedError as exc:
                    quarantined_count += 1
                    update_source_record(conn, sid, status="quarantined")
                    if commit_per_page:
                        conn.commit()
                    ingested_sources.append(
                        IngestedSourceSummary(
                            source_id=sid,
                            attachment_filename=att.filename,
                            sha256=att.sha256,
                            scan_verdict=exc.receipt.verdict,
                            signature=exc.receipt.signature,
                            quarantine_path=exc.receipt.quarantine_path,
                            physical_page_count=0,
                            status="quarantined",
                        )
                    )
                    continue

            validate_pdf_payload(
                att.raw_bytes,
                filename=att.filename,
                max_bytes=cfg.max_upload_bytes,
                max_pages=cfg.max_pdf_pages,
            )

            disk_path = persist_clean_attachment(
                att.raw_bytes, att.filename, att.sha256, receipt, settings=cfg
            )
            if not resume_incomplete_source:
                update_source_record(conn, sid, raw_bytes_path=str(disk_path), status="clean")

            if on_stage is not None:
                on_stage("PROFILING", tid, sid, processed_pages_done, total_pages_seen)

            existing_manifest_rows = conn.execute(
                """
                SELECT physical_page_num, page_type, native_text_chars, vector_drawing_count,
                       embedded_image_area_ratio, text_column_count, orientation_angle,
                       mixed_native_image, has_table_signals, canonical_objects_json, status
                FROM page_manifest
                WHERE source_id = %s
                ORDER BY physical_page_num
                """,
                (str(sid),),
            ).fetchall()
            if existing_manifest_rows:
                from src.extraction.page_profiler import PageProfile

                page_profiles = []
                for mr in existing_manifest_rows:
                    d = dict(mr)
                    raw_canon = d.pop("canonical_objects_json", None) or []
                    if isinstance(raw_canon, str):
                        raw_canon = json.loads(raw_canon)
                    d["canonical_objects"] = raw_canon
                    page_profiles.append(PageProfile.model_validate(d))
                page_count = len(page_profiles)
            else:
                profile = profiler.profile_pdf_file(disk_path, scan_receipt=receipt, source_id=sid, conn=conn)
                page_profiles = profile.pages
                page_count = profile.physical_page_count

            total_pages_seen += page_count

            skip_pages: set[int] = set()
            if job_id is not None:
                cp_rows = conn.execute(
                    """
                    SELECT physical_page_num FROM job_page_checkpoints
                    WHERE job_id = %s AND source_id = %s AND status != 'failed'
                    """,
                    (str(job_id), str(sid)),
                ).fetchall()
                skip_pages.update(int(r["physical_page_num"]) for r in cp_rows)
            if resume_incomplete_source:
                done_pm_rows = conn.execute(
                    """
                    SELECT physical_page_num FROM page_manifest
                    WHERE source_id = %s AND status IN ('completed', 'escalated', 'partially_completed')
                    """,
                    (str(sid),),
                ).fetchall()
                skip_pages.update(int(r["physical_page_num"]) for r in done_pm_rows)

            processed_pages_done += len(skip_pages)
            if commit_per_page:
                conn.commit()
            if on_stage is not None:
                on_stage("EXTRACTING", tid, sid, processed_pages_done, total_pages_seen)

            def _after_page(routed_page: RoutedPageResult) -> None:
                nonlocal processed_pages_done
                processed_pages_done += 1
                if on_page_checkpoint is not None:
                    on_page_checkpoint(
                        sid,
                        routed_page.physical_page_num,
                        routed_page.status,
                        routed_page.selected_tool,
                    )
                if on_stage is not None:
                    on_stage("EXTRACTING", tid, sid, processed_pages_done, total_pages_seen)
                if commit_per_page:
                    conn.commit()

            router.extract_pdf_bytes(
                att.raw_bytes,
                scan_receipt=receipt,
                source_id=sid,
                conn=conn,
                profiles=page_profiles,
                skip_pages=skip_pages or None,
                on_page_complete=_after_page,
                cancel_check=cancel_check,
                job_id=job_id,
            )
            if commit_per_page:
                conn.commit()

            src_row = conn.execute(
                "SELECT status FROM sources WHERE source_id = %s",
                (str(sid),),
            ).fetchone()
            ingested_sources.append(
                IngestedSourceSummary(
                    source_id=sid,
                    attachment_filename=att.filename,
                    sha256=att.sha256,
                    scan_verdict=receipt.verdict,
                    signature=receipt.signature,
                    quarantine_path=receipt.quarantine_path,
                    physical_page_count=page_count,
                    status=str(src_row["status"]) if src_row else "extracted",
                )
            )

    assert thread_id is not None
    t_row = conn.execute(
        "SELECT thread_key, subject FROM threads WHERE thread_id = %s",
        (str(thread_id),),
    ).fetchone()
    if t_row is not None:
        thread_key = str(t_row["thread_key"])
        subject = str(t_row["subject"] or subject)

    if cancel_check is not None and cancel_check():
        from src.extraction.router import JobCancelledError

        raise JobCancelledError("Job cancelled before indexing")

    if on_stage is not None:
        on_stage("INDEXING", thread_id, ingested_sources[0].source_id if ingested_sources else None, processed_pages_done, total_pages_seen)

    # Index only non-quarantined sources + email messages
    chunks = index_thread(conn, thread_id, settings=cfg, telemetry=tel, embedder=embedder)
    if commit_per_page:
        conn.commit()

    primary_sid = next(
        (s.source_id for s in ingested_sources if s.scan_verdict == "CLEAN"),
        ingested_sources[0].source_id if ingested_sources else None,
    )
    q_cnt = 0
    c_cnt = 0
    a_cnt = 0
    if resolve_thread:
        if on_stage is not None:
            on_stage("RESOLVING", thread_id, primary_sid, processed_pages_done, total_pages_seen)
        from src.qa.thread_resolver import ThreadResolver

        resolver = ThreadResolver(settings=cfg, telemetry=tel)
        res = resolver.resolve_thread(
            conn, thread_id=thread_id, source_id=primary_sid, force_refresh=True
        )
        q_cnt = len(res.extracted_questions)
        c_cnt = len(res.active_constraints)
        a_cnt = len(res.ambiguities)
        if commit_per_page:
            conn.commit()

    msg_count = len(get_thread_messages(conn, thread_id))
    return IngestThreadSummary(
        thread_id=thread_id,
        thread_key=thread_key,
        subject=subject,
        message_count=msg_count,
        sources=ingested_sources,
        quarantined_count=quarantined_count,
        chunk_count=len(chunks),
        extracted_question_count=q_cnt,
        active_constraint_count=c_cnt,
        ambiguity_count=a_cnt,
    )


class RetryNeedsReviewReport(BaseModel):
    """Summary of Vision LLM retry pass over status='needs_review' pages (and optional anomaly recheck)."""

    source_id: UUID
    dry_run: bool = False
    recheck_anomalies: bool = False
    flagged_pages: list[int] = Field(default_factory=list)
    anomaly_reasons: dict[int, list[str]] = Field(default_factory=dict)
    retried_pages: list[int] = Field(default_factory=list)
    recovered_pages: list[int] = Field(default_factory=list)
    still_needs_review: list[int] = Field(default_factory=list)
    updated_chunks: int = 0


def retry_needs_review_pages(
    conn: psycopg.Connection,
    source_id: UUID,
    *,
    pdf_path: Path | str | None = None,
    delay_seconds: float = 4.0,
    recheck_anomalies: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
    vision_extractor: VisionLLMExtractor | None = None,
    commit_per_page: bool = True,
) -> RetryNeedsReviewReport:
    """Retry status='needs_review' pages (and optionally re-flag anomalous pages) via Vision LLM."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    src = conn.execute(
        """
        SELECT source_id, thread_id, attachment_filename, raw_bytes_path
        FROM sources
        WHERE source_id = %s
        """,
        (str(source_id),),
    ).fetchone()
    if src is None:
        raise ValueError(f"Unknown source_id: {source_id}")

    # Fail-closed guard: never open PDF if latest ClamAV receipt was not CLEAN
    receipt_row = conn.execute(
        """
        SELECT verdict FROM scan_receipts
        WHERE source_id = %s
        ORDER BY scanned_at DESC
        LIMIT 1
        """,
        (str(source_id),),
    ).fetchone()
    if receipt_row is not None and str(receipt_row["verdict"]) != "CLEAN":
        raise MalwareScanError(
            f"Refusing to process source {source_id}; latest scan verdict={receipt_row['verdict']}"
        )

    flagged_pages: list[int] = []
    anomaly_reasons: dict[int, list[str]] = {}
    bypass_cache_pages: set[int] = set()

    if recheck_anomalies:
        manifest_all = conn.execute(
            """
            SELECT physical_page_num, page_type, vector_drawing_count,
                   has_table_signals, orientation_angle, selected_tool, status
            FROM page_manifest
            WHERE source_id = %s
            ORDER BY physical_page_num ASC
            """,
            (str(source_id),),
        ).fetchall()
        table_rows = conn.execute(
            """
            SELECT st.physical_page_num, st.table_id, st.flattened_headers,
                   st.rows_json, st.row_count, st.col_count
            FROM structured_tables st
            LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
            WHERE st.source_id = %s
              AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
            ORDER BY st.physical_page_num ASC, st.table_id ASC
            """,
            (str(source_id),),
        ).fetchall()
        unit_rows = conn.execute(
            """
            SELECT eu.physical_page_num, eu.unit_id, eu.unit_type, eu.content_text, eu.extractor
            FROM extracted_units eu
            LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
            WHERE eu.source_id = %s
              AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
            ORDER BY eu.physical_page_num ASC, eu.unit_id ASC
            """,
            (str(source_id),),
        ).fetchall()

        tables_by_page: dict[int, list[dict[str, Any]]] = {}
        for tr in table_rows:
            tables_by_page.setdefault(int(tr["physical_page_num"]), []).append(tr)

        units_by_page: dict[int, list[dict[str, Any]]] = {}
        for ur in unit_rows:
            units_by_page.setdefault(int(ur["physical_page_num"]), []).append(ur)

        for pm_row in manifest_all:
            pnum = int(pm_row["physical_page_num"])
            reasons = detect_table_or_chart_anomalies(
                tables_by_page.get(pnum, []),
                units_by_page.get(pnum, []),
                profile=pm_row,
            )
            if reasons:
                flagged_pages.append(pnum)
                anomaly_reasons[pnum] = reasons

        if dry_run:
            return RetryNeedsReviewReport(
                source_id=source_id,
                dry_run=True,
                recheck_anomalies=True,
                flagged_pages=flagged_pages,
                anomaly_reasons=anomaly_reasons,
            )

        if flagged_pages:
            conn.execute(
                """
                UPDATE page_manifest
                SET status = 'needs_review'
                WHERE source_id = %s AND physical_page_num = ANY(%s)
                """,
                (str(source_id), flagged_pages),
            )
            bypass_cache_pages = set(flagged_pages)

    pending_rows = conn.execute(
        """
        SELECT physical_page_num, page_type, vector_drawing_count,
               has_table_signals, orientation_angle, selected_tool
        FROM page_manifest
        WHERE source_id = %s AND status = 'needs_review'
        ORDER BY physical_page_num ASC
        """,
        (str(source_id),),
    ).fetchall()

    if dry_run:
        pending_pages = [int(r["physical_page_num"]) for r in pending_rows]
        return RetryNeedsReviewReport(
            source_id=source_id,
            dry_run=True,
            recheck_anomalies=recheck_anomalies,
            flagged_pages=pending_pages,
            anomaly_reasons={p: ["status:needs_review"] for p in pending_pages},
        )

    if not pending_rows:
        return RetryNeedsReviewReport(
            source_id=source_id,
            dry_run=False,
            recheck_anomalies=recheck_anomalies,
            flagged_pages=flagged_pages,
            anomaly_reasons=anomaly_reasons,
        )

    resolved_pdf = Path(pdf_path) if pdf_path is not None else Path(str(src["raw_bytes_path"] or ""))
    if not resolved_pdf.is_file():
        raise FileNotFoundError(
            f"Clean PDF file not found at {resolved_pdf}; provide --pdf-path"
        )

    tel = telemetry or TelemetryLogger(conn=conn)
    if tel._conn is None:
        tel.bind_connection(conn)

    vision_ext = vision_extractor or VisionLLMExtractor(settings=cfg, telemetry=tel)
    cache = ExtractionCache(cfg.extraction_cache_dir)
    vlm_fp = vision_ext.cache_fingerprint()
    chunker = BGEChunker(cfg)
    embedder = BGEEmbedder(cfg, telemetry=tel)

    thread_id = UUID(str(src["thread_id"])) if src["thread_id"] else None
    att_name = str(src["attachment_filename"] or "")

    retried_pages: list[int] = []
    recovered_pages: list[int] = []
    still_needs_review: list[int] = []
    updated_chunks = 0
    made_live_vlm_call = False
    ocr_router: ExtractionRouter | None = None

    doc = pymupdf.open(resolved_pdf)
    try:
        scale = cfg.render_dpi / 72.0
        matrix = pymupdf.Matrix(scale, scale)

        for row in pending_rows:
            pnum = int(row["physical_page_num"])
            retried_pages.append(pnum)

            page_obj = doc.load_page(pnum - 1)
            raw_png = page_obj.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
            png_bytes, img_w, img_h, _ = auto_deskew_png(
                raw_png,
                hint_orientation=int(row["orientation_angle"] or 0),
            )
            png_hash = cache.png_input_hash(png_bytes)
            vlm_result = (
                None
                if pnum in bypass_cache_pages
                else cache.get(png_hash, "vision_llm", vlm_fp, pnum)
            )

            if vlm_result is None:
                if made_live_vlm_call and delay_seconds > 0:
                    time.sleep(delay_seconds)
                made_live_vlm_call = True
                try:
                    vlm_result = vision_ext.extract_page_png(
                        png_bytes,
                        physical_page_num=pnum,
                        img_width=img_w,
                        img_height=img_h,
                        source_id=source_id,
                    )
                    cache.put(png_hash, "vision_llm", vlm_fp, vlm_result)
                except VisionLLMUnavailableError:
                    if commit_per_page:
                        conn.commit()
                    still_needs_review.append(pnum)
                    continue

            vlm_report = evaluate_page_completeness(vlm_result, png_bytes, cfg, profile=row)
            prev_tool = str(row["selected_tool"] or "").strip()
            base_tool = "" if not prev_tool or prev_tool.startswith("vision_llm") else prev_tool.split("->")[0]
            vlm_tool = "vision_llm"
            # keep the printed text the vision read left out (on every read: a skipped paragraph can still pass
            # the coverage check): OCR lines where the vision read has no unit, table, word or number
            ocr_router = ocr_router or ExtractionRouter(settings=cfg, telemetry=tel, vision_extractor=vision_ext)
            ocr_result = ocr_router._extract_docling_cached(
                png_bytes=png_bytes, png_hash=png_hash, physical_page_num=pnum, source_id=source_id,
                mode=MODE_FAST if "docling_fast" in base_tool else MODE_TABLE,
            )
            vlm_result = align_vision_boxes_to_ocr(vlm_result, ocr_result, img_w, img_h)
            filled = fill_vision_gaps_from_ocr(vlm_result, ocr_result, img_w, img_h)
            if filled is not vlm_result:
                vlm_result, vlm_tool = filled, "vision_llm+ocr_fill"
                vlm_report = evaluate_page_completeness(vlm_result, png_bytes, cfg, profile=row)
            has_content = vlm_report.extracted_chars > 0 or len(vlm_result.tables) > 0
            if not vlm_report.passed and not has_content:
                if commit_per_page:
                    conn.commit()
                still_needs_review.append(pnum)
                continue

            new_status = "escalated" if vlm_report.passed else "partially_completed"
            selected_tool = f"{base_tool}->{vlm_tool}" if base_tool else vlm_tool

            routed = RoutedPageResult(
                physical_page_num=pnum,
                selected_tool=selected_tool,
                escalated_to_vlm=True,
                status=new_status,
                completeness=vlm_report,
                extraction=vlm_result,
            )

            # Remove only this page's chunks first, persist recovered units/tables + manifest,
            # then re-chunk and re-embed only this page's new chunks.
            conn.execute(
                "DELETE FROM chunks WHERE source_id = %s AND physical_page_num = %s",
                (str(source_id), pnum),
            )
            ExtractionRouter._persist_page_result(conn, source_id, routed)
            stitch_source_tables(conn, source_id)

            page_units = conn.execute(
                """
                SELECT eu.unit_id, eu.physical_page_num, eu.unit_type, eu.heading_path,
                       eu.content_text, eu.bbox_json, eu.extraction_run_id, eu.extractor
                FROM extracted_units eu
                LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
                WHERE eu.source_id = %s AND eu.physical_page_num = %s
                  AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
                ORDER BY eu.unit_id
                """,
                (str(source_id), pnum),
            ).fetchall()
            page_tables = conn.execute(
                """
                SELECT st.table_id, st.physical_page_num, st.table_title, st.flattened_headers,
                       st.rows_json, st.markdown_text, st.detected_unit, st.bbox_json,
                       st.extraction_run_id, st.logical_table_id,
                       ts.segment_order, ts.inherited_heading_path
                FROM structured_tables st
                LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
                LEFT JOIN table_segments ts ON ts.table_id = st.table_id
                WHERE st.source_id = %s AND st.physical_page_num = %s
                  AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
                ORDER BY st.table_id
                """,
                (str(source_id), pnum),
            ).fetchall()
            page_tables_boxed = _attach_cached_table_bboxes(cfg.extraction_cache_dir, page_tables)

            unit_chunks = chunker.chunk_extracted_units(
                page_units,
                thread_id=thread_id,
                source_id=source_id,
                attachment_filename=att_name,
            )
            table_chunks = chunker.chunk_structured_tables(
                page_tables_boxed,
                thread_id=thread_id,
                source_id=source_id,
                attachment_filename=att_name,
                units=page_units,
            )
            page_chunks = [*unit_chunks, *table_chunks]
            inserted_ids = embedder.index_chunks(
                conn,
                page_chunks,
                source_id=source_id,
                thread_id=thread_id,
                replace_existing=False,
            )
            build_source_references(conn, source_id)  # the page's chunks (and their references) were replaced
            updated_chunks += len(inserted_ids)
            recovered_pages.append(pnum)
            if commit_per_page:
                conn.commit()
    finally:
        doc.close()

    return RetryNeedsReviewReport(
        source_id=source_id,
        dry_run=False,
        recheck_anomalies=recheck_anomalies,
        flagged_pages=flagged_pages,
        anomaly_reasons=anomaly_reasons,
        retried_pages=retried_pages,
        recovered_pages=recovered_pages,
        still_needs_review=still_needs_review,
        updated_chunks=updated_chunks,
    )


def list_page_extraction_runs(
    conn: psycopg.Connection,
    source_id: UUID,
    physical_page_num: int,
) -> list[dict[str, Any]]:
    """List immutable extraction run history for one page alongside unit/table/finding counts."""
    rows = conn.execute(
        """
        SELECT er.run_id, er.source_id, er.physical_page_num, er.version_num, er.job_id,
               er.selected_tool, er.extractor_version, er.escalated_to_vlm, er.status,
               er.ink_coverage_ratio, er.extracted_bbox_coverage, er.confidence,
               er.completeness_passed, er.issues_json, er.is_current,
               er.superseded_by_run_id, er.notes, er.created_at,
               (SELECT COUNT(*) FROM extracted_units eu WHERE eu.extraction_run_id = er.run_id) AS unit_count,
               (SELECT COUNT(*) FROM structured_tables st WHERE st.extraction_run_id = er.run_id) AS table_count,
               (SELECT COUNT(*) FROM validation_findings vf WHERE vf.run_id = er.run_id AND vf.resolved = FALSE) AS open_findings
        FROM extraction_runs er
        WHERE er.source_id = %s AND er.physical_page_num = %s
        ORDER BY er.version_num DESC
        """,
        (str(source_id), physical_page_num),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["run_id"] = str(item["run_id"])
        item["source_id"] = str(item["source_id"])
        item["job_id"] = str(item["job_id"]) if item.get("job_id") else None
        item["superseded_by_run_id"] = (
            str(item["superseded_by_run_id"]) if item.get("superseded_by_run_id") else None
        )
        if item.get("created_at") is not None:
            item["created_at"] = item["created_at"].isoformat()
        out.append(item)
    return out


def rollback_page_extraction_run(
    conn: psycopg.Connection,
    source_id: UUID,
    physical_page_num: int,
    target_run_id: UUID,
    *,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
) -> dict[str, Any]:
    """Non-destructively switch page_manifest.current_run_id to a historical run and rebuild that page's chunks."""
    cfg = settings or get_settings()
    src = conn.execute(
        "SELECT source_id, thread_id, attachment_filename FROM sources WHERE source_id = %s",
        (str(source_id),),
    ).fetchone()
    if src is None:
        raise ValueError(f"Unknown source_id: {source_id}")

    target = conn.execute(
        """
        SELECT run_id, version_num, selected_tool, escalated_to_vlm,
               ink_coverage_ratio, extracted_bbox_coverage, confidence, status
        FROM extraction_runs
        WHERE run_id = %s AND source_id = %s AND physical_page_num = %s
        """,
        (str(target_run_id), str(source_id), physical_page_num),
    ).fetchone()
    if target is None:
        raise ValueError(
            f"Run {target_run_id} not found for source {source_id} page {physical_page_num}"
        )

    conn.execute(
        """
        UPDATE extraction_runs
        SET is_current = FALSE
        WHERE source_id = %s AND physical_page_num = %s AND is_current = TRUE
        """,
        (str(source_id), physical_page_num),
    )
    conn.execute(
        "UPDATE extraction_runs SET is_current = TRUE WHERE run_id = %s",
        (str(target_run_id),),
    )
    conn.execute(
        """
        UPDATE page_manifest
        SET current_run_id = %s,
            selected_tool = %s,
            escalated_to_vlm = %s,
            ink_coverage_ratio = %s,
            extracted_bbox_coverage = %s,
            confidence = %s,
            status = %s
        WHERE source_id = %s AND physical_page_num = %s
        """,
        (
            str(target_run_id),
            target["selected_tool"],
            bool(target["escalated_to_vlm"]),
            target["ink_coverage_ratio"],
            target["extracted_bbox_coverage"],
            target["confidence"],
            target["status"],
            str(source_id),
            physical_page_num,
        ),
    )

    conn.execute(
        "DELETE FROM chunks WHERE source_id = %s AND physical_page_num = %s",
        (str(source_id), physical_page_num),
    )
    stitch_source_tables(conn, source_id)

    page_units = conn.execute(
        """
        SELECT unit_id, physical_page_num, unit_type, heading_path,
               content_text, bbox_json, extraction_run_id, extractor
        FROM extracted_units
        WHERE source_id = %s AND physical_page_num = %s AND extraction_run_id = %s
        ORDER BY unit_id
        """,
        (str(source_id), physical_page_num, str(target_run_id)),
    ).fetchall()
    page_tables = conn.execute(
        """
        SELECT st.table_id, st.physical_page_num, st.table_title, st.flattened_headers,
               st.rows_json, st.markdown_text, st.detected_unit, st.bbox_json,
               st.extraction_run_id, st.logical_table_id,
               ts.segment_order, ts.inherited_heading_path
        FROM structured_tables st
        LEFT JOIN table_segments ts ON ts.table_id = st.table_id
        WHERE st.source_id = %s AND st.physical_page_num = %s AND st.extraction_run_id = %s
        ORDER BY st.table_id
        """,
        (str(source_id), physical_page_num, str(target_run_id)),
    ).fetchall()
    page_tables_boxed = _attach_cached_table_bboxes(cfg.extraction_cache_dir, page_tables)

    thread_id = UUID(str(src["thread_id"])) if src["thread_id"] else None
    att_name = str(src["attachment_filename"] or "")
    chunker = BGEChunker(cfg)
    embedder = BGEEmbedder(cfg, telemetry=telemetry)
    unit_chunks = chunker.chunk_extracted_units(
        page_units,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
    )
    table_chunks = chunker.chunk_structured_tables(
        page_tables_boxed,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
        units=page_units,
    )
    page_chunks = [*unit_chunks, *table_chunks]
    inserted_ids = embedder.index_chunks(
        conn,
        page_chunks,
        source_id=source_id,
        thread_id=thread_id,
        replace_existing=False,
    )
    build_source_references(conn, source_id)
    return {
        "source_id": str(source_id),
        "physical_page_num": physical_page_num,
        "restored_run_id": str(target_run_id),
        "version_num": int(target["version_num"]),
        "status": target["status"],
        "selected_tool": target["selected_tool"],
        "restored_units": len(page_units),
        "restored_tables": len(page_tables),
        "reindexed_chunks": len(inserted_ids),
    }


def list_source_logical_tables(
    conn: psycopg.Connection,
    source_id: UUID,
) -> list[dict[str, Any]]:
    """List logical tables and their ordered physical segments for a PDF source."""
    lt_rows = conn.execute(
        """
        SELECT logical_table_id, source_id, canonical_title, heading_path,
               detected_unit, col_count, flattened_headers, start_page_num,
               end_page_num, segment_count, total_rows, stitch_confidence,
               stitch_status, created_at
        FROM logical_tables
        WHERE source_id = %s
        ORDER BY start_page_num ASC, logical_table_id ASC
        """,
        (str(source_id),),
    ).fetchall()
    if not lt_rows:
        return []

    seg_rows = conn.execute(
        """
        SELECT ts.segment_id, ts.logical_table_id, ts.table_id, ts.physical_page_num,
               ts.segment_order, ts.match_confidence, ts.match_reasons_json,
               ts.inherited_heading_path, st.table_title, st.row_count, st.col_count
        FROM table_segments ts
        JOIN structured_tables st ON st.table_id = ts.table_id
        WHERE ts.source_id = %s
        ORDER BY ts.logical_table_id, ts.segment_order ASC
        """,
        (str(source_id),),
    ).fetchall()
    segs_by_lt: dict[str, list[dict[str, Any]]] = {}
    for sr in seg_rows:
        lid = str(sr["logical_table_id"])
        segs_by_lt.setdefault(lid, []).append(
            {
                "segment_id": str(sr["segment_id"]),
                "table_id": str(sr["table_id"]),
                "physical_page_num": int(sr["physical_page_num"]),
                "segment_order": int(sr["segment_order"]),
                "match_confidence": float(sr["match_confidence"]),
                "match_reasons": sr["match_reasons_json"] or [],
                "inherited_heading_path": sr["inherited_heading_path"],
                "table_title": sr["table_title"],
                "row_count": int(sr["row_count"] or 0),
                "col_count": int(sr["col_count"] or 0),
            }
        )

    out: list[dict[str, Any]] = []
    for lt in lt_rows:
        lid = str(lt["logical_table_id"])
        out.append(
            {
                "logical_table_id": lid,
                "source_id": str(lt["source_id"]),
                "canonical_title": lt["canonical_title"],
                "heading_path": lt["heading_path"],
                "detected_unit": lt["detected_unit"],
                "col_count": int(lt["col_count"] or 0),
                "flattened_headers": lt["flattened_headers"] or [],
                "start_page_num": int(lt["start_page_num"]),
                "end_page_num": int(lt["end_page_num"]),
                "segment_count": int(lt["segment_count"]),
                "total_rows": int(lt["total_rows"] or 0),
                "stitch_confidence": float(lt["stitch_confidence"]),
                "stitch_status": lt["stitch_status"],
                "created_at": lt["created_at"].isoformat() if lt.get("created_at") else None,
                "segments": segs_by_lt.get(lid, []),
            }
        )
    return out
