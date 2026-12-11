"""ACID PostgreSQL persistence helpers for intake, profiling, and readback."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import psycopg

from src.intake.email_parser import ExtractedAttachment, ParsedEmailMessage, ParsedEmailThread


def create_source_record(
    conn: psycopg.Connection,
    *,
    thread: ParsedEmailThread,
    attachment: ExtractedAttachment,
    raw_bytes_path: str = "",
    status: str = "scanning",
) -> UUID:
    """Insert a source record for an email attachment and return its UUID."""
    source_id = uuid4()
    conn.execute(
        """
        INSERT INTO sources (
            source_id, email_filename, subject, attachment_filename,
            raw_bytes_path, sha256, byte_size, physical_page_count, status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, 0, %s)
        """,
        (
            str(source_id),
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
) -> None:
    """Update raw_bytes_path and/or status on an existing source row."""
    if raw_bytes_path is not None and status is not None:
        conn.execute(
            "UPDATE sources SET raw_bytes_path = %s, status = %s WHERE source_id = %s",
            (raw_bytes_path, status, str(source_id)),
        )
    elif raw_bytes_path is not None:
        conn.execute(
            "UPDATE sources SET raw_bytes_path = %s WHERE source_id = %s",
            (raw_bytes_path, str(source_id)),
        )
    elif status is not None:
        conn.execute(
            "UPDATE sources SET status = %s WHERE source_id = %s",
            (status, str(source_id)),
        )


def save_email_messages(
    conn: psycopg.Connection,
    source_id: UUID,
    messages: list[ParsedEmailMessage],
) -> list[UUID]:
    """Persist chronologically ordered email messages for a source."""
    inserted_ids: list[UUID] = []
    for msg in messages:
        msg_id = uuid4()
        conn.execute(
            """
            INSERT INTO email_messages (
                message_id, source_id, rfc_message_id, in_reply_to,
                references_json, sender, recipients, sent_at_utc,
                sequence_num, body_text
            )
            VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s, %s)
            """,
            (
                str(msg_id),
                str(source_id),
                msg.rfc_message_id,
                msg.in_reply_to,
                json.dumps(msg.references),
                msg.sender,
                json.dumps(msg.recipients),
                msg.sent_at_utc,
                msg.sequence_num,
                msg.body_text,
            ),
        )
        inserted_ids.append(msg_id)
    return inserted_ids
