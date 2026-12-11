"""ACID PostgreSQL persistence helpers for threads, sources, email messages, and readback."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import psycopg

from src.intake.email_parser import (
    ExtractedAttachment,
    ParsedEmailMessage,
    ParsedEmailThread,
    _sort_messages_chronologically,
)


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
               s.attachment_filename, s.sha256, s.byte_size,
               s.physical_page_count, s.status, s.created_at
        FROM sources s
        WHERE s.thread_id = %s
        ORDER BY s.created_at, s.attachment_filename
        """,
        (str(thread_id),),
    ).fetchall()
