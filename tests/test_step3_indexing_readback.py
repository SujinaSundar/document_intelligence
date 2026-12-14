"""Step 3 tests: BGE token-safe chunking, index_metadata lock, hybrid lookup, and post-restart readback."""

from __future__ import annotations

import subprocess
import time
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

import pymupdf
import pytest

from src.config import Settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import (
    create_source_record,
    index_thread,
    resolve_or_create_thread,
    update_source_record,
    upsert_thread_messages,
    verify_readback,
)
from src.extraction.page_profiler import PageProfiler
from src.extraction.router import ExtractionRouter
from src.indexing.chunker import BGEChunker, count_tokens
from src.indexing.embedder import BGEEmbedder, IndexMetadataMismatchError, _format_pgvector
from src.intake.email_parser import parse_eml_bytes
from src.intake.malware_scanner import ClamAVScanner, persist_clean_attachment
from src.telemetry import TelemetryLogger


def _build_pdf_with_text(title: str, paragraphs: list[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 60), title, fontsize=15)
    y = 95
    for para in paragraphs:
        rect = pymupdf.Rect(50, y, 560, min(760, y + 120))
        page.insert_textbox(rect, para, fontsize=11)
        y += 105
    return doc.tobytes()


def test_chunker_token_safety_long_table_prose_and_emails() -> None:
    chunker = BGEChunker()
    thread_id = uuid4()
    source_id = uuid4()
    table_id = uuid4()

    # 1. Long 50-row table -> must split into header-repeating row-groups <= 420 BGE tokens
    long_rows = [
        [
            f"SKU-{1000 + i}",
            f"Industrial valve assembly variant {i} with stainless steel flange",
            f"${120 + i}.50",
            "USD",
        ]
        for i in range(50)
    ]
    tbl_chunks = chunker.chunk_structured_tables(
        [
            {
                "table_id": table_id,
                "physical_page_num": 1,
                "table_title": "Approved Hardware Schedule",
                "flattened_headers": ["Item Code", "Description", "Unit Price", "Currency"],
                "rows_json": long_rows,
                "detected_unit": "USD",
            }
        ],
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename="hardware.pdf",
    )
    assert len(tbl_chunks) > 2
    for ch in tbl_chunks:
        assert ch.chunk_type == "table_row_group"
        assert ch.parent_table_id == table_id
        assert ch.source_id == source_id
        assert ch.thread_id == thread_id
        assert ch.token_count <= 420
        assert count_tokens(ch.content_text) == ch.token_count
        assert "| Item Code | Description | Unit Price | Currency |" in ch.content_text
        assert "| --- | --- | --- | --- |" in ch.content_text

    # 2. Long prose (~1,100 tokens) -> split <= 420 tokens with overlap
    long_prose = " ".join(
        f"Clause {i}: All regional freight invoices reference contract PO-2025-8841 and settle within 30 days."
        for i in range(70)
    )
    prose_chunks = chunker.chunk_extracted_units(
        [
            {
                "unit_id": uuid4(),
                "physical_page_num": 2,
                "unit_type": "text",
                "heading_path": "Payment Terms",
                "content_text": long_prose,
            }
        ],
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename="hardware.pdf",
    )
    assert len(prose_chunks) >= 3
    for ch in prose_chunks:
        assert ch.chunk_type == "prose"
        assert ch.token_count <= 420
        assert count_tokens(ch.content_text) <= 420
        assert "[Section: Payment Terms]" in ch.content_text

    # 3. Long email message -> chunked with thread_id set and source_id=NULL
    long_email = " ".join(
        f"Update {i}: Confirming expedited tier pricing for SKU-1009 applies retroactively."
        for i in range(60)
    )
    email_chunks = chunker.chunk_email_messages(
        [
            {
                "message_id": uuid4(),
                "rfc_message_id": "<msg-1@example.com>",
                "sequence_num": 1,
                "sender": "buyer@example.com",
                "subject": "Freight Override",
                "sent_at_utc": "2025-11-12T10:00:00+00:00",
                "body_text": long_email,
            }
        ],
        thread_id=thread_id,
    )
    assert len(email_chunks) >= 2
    for ch in email_chunks:
        assert ch.chunk_type == "email_message"
        assert ch.thread_id == thread_id
        assert ch.source_id is None
        assert ch.physical_page_num is None
        assert ch.token_count <= 420
        assert count_tokens(ch.content_text) <= 420


def test_index_metadata_mismatch_rejected_and_hybrid_search_plus_restart_readback(tmp_path: Path) -> None:
    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    settings.ensure_directories()
    apply_schema(settings=settings)

    # Build a 2-PDF thread with exact identifiers & amounts
    pdf_a = _build_pdf_with_text(
        "PURCHASE ORDER SPECIFICATION",
        [
            "Purchase Order PO-2025-8841 covers SKU-994B precision actuators at $14,825.50 net total.",
            "Delivery destination is Warehouse North Dock 4 under standard SLA terms.",
        ],
    )
    pdf_b = _build_pdf_with_text(
        "SUPPLIER WARRANTY ADDENDUM",
        [
            "Warranty Reference WR-7710 extends coverage on SKU-994B for 36 months from acceptance.",
        ],
    )

    uid = uuid4().hex[:8]
    eml = EmailMessage()
    eml["Message-ID"] = f"<step3-{uid}@example.com>"
    eml["From"] = "Procurement <proc@example.com>"
    eml["To"] = "Finance <fin@example.com>"
    eml["Subject"] = "PO-2025-8841 Package"
    eml["Date"] = "Thu, 13 Nov 2025 12:00:00 +0000"
    eml.set_content(
        "Please verify the total amount $14,825.50 for PO-2025-8841.\n\n"
        "On Thu, Nov 13, 2025 at 09:00 AM, Ops <ops@example.com> wrote:\n"
        "> Earlier draft PO-2025-8840 is superseded by PO-2025-8841."
    )
    eml.add_attachment(pdf_a, maintype="application", subtype="pdf", filename="po_spec.pdf")
    eml.add_attachment(pdf_b, maintype="application", subtype="pdf", filename="warranty.pdf")

    thread = parse_eml_bytes(eml.as_bytes(), "po_package.eml")
    telemetry = TelemetryLogger()
    scanner = ClamAVScanner(settings=settings, telemetry=telemetry)
    profiler = PageProfiler(settings=settings, telemetry=telemetry)
    router = ExtractionRouter(settings=settings, telemetry=telemetry)
    embedder = BGEEmbedder(settings=settings, telemetry=telemetry)

    with get_connection(settings) as conn:
        telemetry.bind_connection(conn)
        thread_id = resolve_or_create_thread(conn, thread)
        msg_map = upsert_thread_messages(conn, thread_id, thread.messages)

        for att in thread.attachments:
            source_id = create_source_record(
                conn,
                thread=thread,
                attachment=att,
                thread_id=thread_id,
                attached_by_message_id=msg_map.get(att.origin_rfc_message_id or ""),
                status="scanning",
            )
            receipt = scanner.scan_bytes(
                att.raw_bytes,
                filename=att.filename,
                source_id=source_id,
                conn=conn,
                raise_on_infected=True,
            )
            disk_path = persist_clean_attachment(
                att.raw_bytes,
                att.filename,
                att.sha256,
                receipt,
                settings=settings,
            )
            update_source_record(conn, source_id, raw_bytes_path=str(disk_path), status="clean")
            profiler.profile_pdf_file(disk_path, scan_receipt=receipt, source_id=source_id, conn=conn)
            router.extract_pdf_bytes(att.raw_bytes, scan_receipt=receipt, source_id=source_id, conn=conn)

        indexed_chunks = index_thread(conn, thread_id, settings=settings, telemetry=telemetry, embedder=embedder)
        conn.commit()

        expected_ids = {c.chunk_id for c in indexed_chunks}
        assert len(expected_ids) >= 4
        assert max(c.token_count for c in indexed_chunks) <= 420

        # 1. Verify index_metadata lock rejects mismatched model or dimension
        bad_model_embedder = BGEEmbedder(
            settings=settings,
            model_name="BAAI/bge-small-en-v1.5",
            embedding_dim=384,
        )
        with pytest.raises(IndexMetadataMismatchError):
            bad_model_embedder.index_chunks(conn, indexed_chunks[:1], thread_id=thread_id)
        conn.rollback()

        bad_dim_embedder = BGEEmbedder(
            settings=settings,
            model_name="BAAI/bge-base-en-v1.5",
            embedding_dim=1024,
        )
        with pytest.raises(IndexMetadataMismatchError):
            bad_dim_embedder.index_chunks(conn, indexed_chunks[:1], thread_id=thread_id)
        conn.rollback()

        # 2. Verify exact lexical (tsvector + pg_trgm) + dense (pgvector HNSW) retrieval works
        tsv_hits = conn.execute(
            """
            SELECT chunk_id, content_text
            FROM chunks
            WHERE thread_id = %s
              AND tsv @@ websearch_to_tsquery('english', 'PO-2025-8841')
            """,
            (str(thread_id),),
        ).fetchall()
        assert len(tsv_hits) >= 2

        trgm_hits = conn.execute(
            """
            SELECT chunk_id, content_text
            FROM chunks
            WHERE thread_id = %s
              AND (content_text ILIKE %s OR word_similarity(%s, content_text) > 0.35)
            """,
            (str(thread_id), "%14,825.50%", "SKU-994B"),
        ).fetchall()
        assert len(trgm_hits) >= 1

        q_vec = _format_pgvector(embedder.embed_query("How many months is the warranty on SKU-994B?"))
        vec_hits = conn.execute(
            """
            SELECT chunk_id, content_text, (embedding <=> %s::vector) AS dist
            FROM chunks
            WHERE thread_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 2
            """,
            (q_vec, str(thread_id), q_vec),
        ).fetchall()
        assert len(vec_hits) >= 1
        assert "36 months" in vec_hits[0]["content_text"] or "Warranty" in vec_hits[0]["content_text"]

    # 3. Restart PostgreSQL container and verify 100% readback parity
    subprocess.run(["docker", "compose", "restart", "postgres"], check=True)

    last_err: Exception | None = None
    reconnected_conn = None
    for _ in range(20):
        try:
            reconnected_conn = get_connection(settings)
            break
        except Exception as exc:
            last_err = exc
            time.sleep(1.0)
    assert reconnected_conn is not None, f"Postgres failed to reconnect after restart: {last_err}"

    with reconnected_conn as conn_after:
        report = verify_readback(conn_after, thread_id, expected_chunk_ids=expected_ids)
        assert report.passed is True, f"Readback failed: {report.errors}"
        assert report.chunk_parity_match is True
        assert report.max_token_count <= 420
        assert len(report.source_reports) == 2
        assert all(sr.sha256_match and sr.page_count_match and sr.chunk_parity_match for sr in report.source_reports)
        assert report.email_chunk_count >= 2


def test_spatial_heading_to_table_context_linking_and_token_limit() -> None:
    """Verify table_row_group chunks spatially inherit above-table headings/banners and link their unit_ids."""
    banner_uid = uuid4()
    heading_uid = uuid4()
    below_uid = uuid4()
    table_id = uuid4()
    source_id = uuid4()
    thread_id = uuid4()

    units = [
        {
            "unit_id": banner_uid,
            "physical_page_num": 5,
            "unit_type": "text",
            "content_text": "Annual Financial Statements 2024-25",
            "bbox_json": {"x0": 40, "y0": 20, "x1": 500, "y1": 55, "coord_space": "norm_1000", "width": 1000, "height": 1000},
        },
        {
            "unit_id": heading_uid,
            "physical_page_num": 5,
            "unit_type": "heading",
            "content_text": "Consolidated Statement of Comprehensive Net Expenditure",
            "bbox_json": {"x0": 40, "y0": 95, "x1": 900, "y1": 145, "coord_space": "norm_1000", "width": 1000, "height": 1000},
        },
        {
            "unit_id": below_uid,
            "physical_page_num": 5,
            "unit_type": "heading",
            "content_text": "Following Section Below Table",
            "bbox_json": {"x0": 40, "y0": 810, "x1": 600, "y1": 850, "coord_space": "norm_1000", "width": 1000, "height": 1000},
        },
    ]
    tables = [
        {
            "table_id": table_id,
            "physical_page_num": 5,
            "table_title": None,
            "detected_unit": "£m",
            "flattened_headers": ["Line Item", "2024-25", "2023-24 (Restated)"],
            "rows_json": [
                ["Net Expenditure After Tax", "33,286", "38,434"],
                ["Administration Costs", "412", "398"],
            ],
            "bbox_json": {"x0": 40, "y0": 170, "x1": 940, "y1": 750, "coord_space": "norm_1000", "width": 1000, "height": 1000},
        }
    ]

    chunker = BGEChunker()
    t_chunks = chunker.chunk_structured_tables(
        tables,
        thread_id=thread_id,
        source_id=source_id,
        attachment_filename="accounts.pdf",
        units=units,
    )
    assert len(t_chunks) == 1
    ch = t_chunks[0]
    assert ch.token_count <= 420
    assert ch.content_text.startswith("[Section: Annual Financial Statements 2024-25 > Consolidated Statement of Comprehensive Net Expenditure]\n")
    assert "Consolidated Statement of Comprehensive Net Expenditure" in ch.content_text
    assert "Following Section Below Table" not in ch.content_text
    assert ch.metadata_json["heading_path"] == "Annual Financial Statements 2024-25 > Consolidated Statement of Comprehensive Net Expenditure"
    assert ch.metadata_json["unit_ids"] == [str(banner_uid), str(heading_uid)]

