"""ACID PostgreSQL persistence helpers for threads, sources, email messages, and readback."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.indexing.chunker import BGEChunker, ChunkRecord
from src.indexing.embedder import BGEEmbedder
from src.intake.email_parser import (
    ExtractedAttachment,
    ParsedEmailMessage,
    ParsedEmailThread,
    _sort_messages_chronologically,
)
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

    units = conn.execute(
        """
        SELECT unit_id, physical_page_num, unit_type, heading_path, content_text
        FROM extracted_units
        WHERE source_id = %s
        ORDER BY physical_page_num, unit_id
        """,
        (str(source_id),),
    ).fetchall()

    tables = conn.execute(
        """
        SELECT table_id, physical_page_num, table_title, flattened_headers,
               rows_json, detected_unit
        FROM structured_tables
        WHERE source_id = %s
        ORDER BY physical_page_num, table_id
        """,
        (str(source_id),),
    ).fetchall()

    unit_chunks = ch.chunk_extracted_units(
        units,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
    )
    table_chunks = ch.chunk_structured_tables(
        tables,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename=att_name,
    )
    all_chunks = [*unit_chunks, *table_chunks]
    emb.index_chunks(conn, all_chunks, source_id=source_id, thread_id=thread_id, replace_existing=True)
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
