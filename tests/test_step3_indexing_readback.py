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



def test_long_prose_chunks_keep_original_text() -> None:
    """Split chunks must be slices of the source text, not lower-cased WordPiece decodes ("treasury ' s")."""
    from src.indexing.chunker import split_text_token_safe

    para = "HM Treasury's zero-based review (ZBR) moved £2.26bn. Inflation fell to 1.7%, lowest since April 2021."
    text = "\n\n".join(f"{para} Item {i}." for i in range(40))
    pieces = split_text_token_safe(text, max_tokens=120, overlap_tokens=20, prefix="[Section: Overview]\n")
    assert len(pieces) > 2
    for p in pieces:
        assert p.startswith("[Section: Overview]\n")
        assert p.removeprefix("[Section: Overview]\n") in text  # verbatim slice: case, punctuation, newlines kept
        assert count_tokens(p) <= 120


def test_two_column_page_units_are_chunked_in_reading_order() -> None:
    """Units arrive in random (unit_id) order; prose must read left column top-down, then right column."""
    import random

    def unit(text: str, x0: float, y0: float, x1: float) -> dict:
        box = {"x0": x0, "y0": y0, "x1": x1, "y1": y0 + 40, "coord_space": "image_px", "width": 2550, "height": 3300}
        return {"unit_id": str(uuid4()), "physical_page_num": 9, "unit_type": "text", "heading_path": None,
                "content_text": text, "bbox_json": box, "extraction_run_id": None}

    title = unit("Overview of the year", 330, 60, 2200)  # full-width line above both columns
    left = [unit(f"L{i} left column line.", 330 + (i % 2) * 4, 160 + 50 * i, 1150) for i in range(6)]
    right = [unit(f"R{i} right column line.", 1308, 162 + 50 * i, 2200) for i in range(6)]
    units = [title, *left, *right]
    random.Random(7).shuffle(units)

    chunks = BGEChunker().chunk_extracted_units(units, thread_id=None, source_id=uuid4())
    text = " ".join(c.content_text for c in chunks)
    order = [t for t in text.replace(".", " ").split() if t[:1] in "LR" and t[1:].isdigit()]
    assert text.startswith("Overview of the year")
    assert order == [f"L{i}" for i in range(6)] + [f"R{i}" for i in range(6)]


def test_long_prose_chunks_start_and_end_on_word_boundaries() -> None:
    from src.indexing.chunker import split_text_token_safe

    text = " ".join(f"Transformation Authority (NISTA) reconfiguration{i} paragraph." for i in range(80))
    words = set(text.split())
    for p in split_text_token_safe(text, max_tokens=100, overlap_tokens=30):
        assert p.split()[0] in words and p.split()[-1] in words
        assert count_tokens(p) <= 100


def _kpi_page_units() -> list[dict]:
    """Page-21-like layout: a KPI block (heading box with text beside it, figures below), then a section
    heading alone on its row, its paragraph and a table; no unit carries a heading_path."""
    def u(uid: str, utype: str, text: str, x0: float, y0: float, x1: float, y1: float) -> dict:
        return {
            "unit_id": uid, "physical_page_num": 21, "unit_type": utype, "heading_path": None,
            "content_text": text, "extraction_run_id": None,
            "bbox_json": {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "coord_space": "norm_1000"},
        }

    return [
        u("hdr", "text", "Performance Report", 750, 5, 900, 20),
        u("kpi", "heading", "KPI: Net Financial Debt as a % of GDP", 130, 50, 320, 150),
        u("kpi_txt", "text", "This shows the total amount of money the government owes.", 335, 50, 860, 110),
        u("kpi_box", "text", "Net financial debt as a % of GDP", 130, 170, 320, 260),
        u("kpi_val", "text", "82.5%", 350, 190, 450, 250),
        u("kpi_note", "text", "Net financial debt rose to 82.5% of GDP.", 600, 165, 860, 270),
        u("src", "footnote", "Source: Office for National Statistics", 130, 290, 380, 302),
        u("risk_h", "heading", "Related Issues and risks", 130, 318, 430, 336),
        u("risk_p", "text", "Alongside the Risk Management Framework, the OBR analyses fiscal risks.", 130, 345, 870, 430),
        u("foot", "text", "HM Treasury Annual Report & Accounts 2024-25", 130, 970, 480, 980),
    ]


def _with_running_lines(units: list[dict]) -> list[dict]:
    """Add pages 22-23 carrying the same running header/footer, so they are recognised as page furniture."""
    extra = []
    for p in (22, 23):
        for u in units:
            if u["unit_id"] in {"hdr", "foot"}:
                extra.append({**u, "unit_id": f"{u['unit_id']}{p}", "physical_page_num": p})
    return [*units, *extra]


def test_running_lines_are_furniture_but_a_one_off_bottom_line_is_not() -> None:
    from src.indexing.chunker import _running_furniture

    units = _with_running_lines(_kpi_page_units())
    contact = {**units[0], "unit_id": "email", "content_text": "Email: public.enquiries@example.gov.uk",
               "bbox_json": {"x0": 130, "y0": 937, "x1": 500, "y1": 949, "coord_space": "norm_1000"}}
    page_no = {**contact, "unit_id": "pno", "content_text": "20", "bbox_json": {**contact["bbox_json"], "y0": 960, "y1": 975}}
    furniture = _running_furniture([*units, contact, page_no])
    assert {"hdr", "foot", "pno"} <= furniture and "email" not in furniture


def test_heading_alone_on_its_row_ends_the_block_above_it() -> None:
    from src.indexing.chunker import _reading_order

    from src.indexing.chunker import _running_furniture

    units = _kpi_page_units()
    order = [u["unit_id"] for u in _reading_order(units, _running_furniture(_with_running_lines(units)))]
    kpi_block = {"kpi", "kpi_txt", "kpi_box", "kpi_val", "kpi_note", "src"}
    assert max(order.index(x) for x in kpi_block) < order.index("risk_h") < order.index("risk_p")


def test_units_without_section_take_the_preceding_heading() -> None:
    from uuid import uuid4

    from src.indexing.chunker import BGEChunker

    chunks = BGEChunker().chunk_extracted_units(_with_running_lines(_kpi_page_units()), thread_id=None, source_id=uuid4())
    chunks = [c for c in chunks if c.physical_page_num == 21]
    by_section: dict = {}
    for c in chunks:
        by_section[c.metadata_json.get("heading_path")] = by_section.get(c.metadata_json.get("heading_path"), "") + c.content_text
    assert sum(1 for c in chunks if c.metadata_json.get("heading_path") == "KPI: Net Financial Debt as a % of GDP") == 1
    kpi = by_section["KPI: Net Financial Debt as a % of GDP"]
    risk = by_section["Related Issues and risks"]
    assert "This shows the total amount" in kpi and "82.5%" in kpi and "Alongside" not in kpi
    assert "Alongside the Risk Management Framework" in risk and "82.5%" not in risk
    # page furniture (running header/footer) is not pulled into a section
    assert "Annual Report & Accounts" not in kpi + risk


def test_table_heading_skips_top_block_heading_with_text_beside_it() -> None:
    from src.indexing.chunker import _resolve_table_heading_context

    table = {"bbox_json": {"x0": 130, "y0": 450, "x1": 870, "y1": 900, "coord_space": "norm_1000"}}
    heading, _ = _resolve_table_heading_context(table, _kpi_page_units())
    assert heading == "Performance Report > Related Issues and risks"


def test_heading_split_over_stacked_lines_becomes_one_section() -> None:
    from uuid import uuid4

    from src.indexing.chunker import BGEChunker

    def u(utype: str, text: str, y0: float, y1: float) -> dict:
        return {"unit_id": str(uuid4()), "physical_page_num": 122, "unit_type": utype, "heading_path": None,
                "content_text": text, "extraction_run_id": None,
                "bbox_json": {"x0": 130, "y0": y0, "x1": 400, "y1": y1, "coord_space": "norm_1000"}}

    units = [
        u("heading", "European Bank", 210, 226), u("text", "for Reconstruction", 229, 245),
        u("heading", "and Development", 248, 264),
        u("text", "The EBRD was set up in 1991.", 280, 300),
    ]
    chunks = BGEChunker().chunk_extracted_units(units, thread_id=None, source_id=uuid4())
    assert {c.metadata_json.get("heading_path") for c in chunks} == {"European Bank for Reconstruction and Development"}


def test_row_order_sections_from_docling_are_recomputed_in_reading_order() -> None:
    """Docling labels each line with the last heading in row order across the page, which crosses columns;
    a vision model's own section is kept."""
    from uuid import uuid4

    from src.indexing.chunker import BGEChunker

    def u(utype: str, text: str, x0: float, y0: float, heading: str | None, extractor: str = "docling_table") -> dict:
        return {"unit_id": str(uuid4()), "physical_page_num": 5, "unit_type": utype, "heading_path": heading,
                "content_text": text, "extraction_run_id": None, "extractor": extractor,
                "bbox_json": {"x0": x0, "y0": y0, "x1": x0 + 350, "y1": y0 + 15, "coord_space": "norm_1000"}}

    units = [
        u("heading", "Left Heading", 130, 100, "Left Heading"),
        u("heading", "Right Heading", 510, 100, "Right Heading"),
        u("text", "Left body line.", 130, 120, "Right Heading"),  # docling row order: wrong section
        u("text", "Right body line.", 510, 120, "Right Heading"),
        u("text", "Sidebar note.", 130, 140, "Model Section", extractor="vision_llm"),
    ]
    chunks = BGEChunker().chunk_extracted_units(units, thread_id=None, source_id=uuid4())
    section_of = {line: c.metadata_json.get("heading_path") for c in chunks for line in c.content_text.split("\n")}
    assert section_of["Left body line."] == "Left Heading"
    assert section_of["Right body line."] == "Right Heading"
    assert section_of["Sidebar note."] == "Model Section"


def test_top_heading_below_body_text_is_not_a_page_banner_for_later_tables() -> None:
    """Page 53 layout: a paragraph carried over at the top, then Figure 7's title (still in the top 12%) and
    chart, then Figure 8's title and chart. Figure 7's title belongs to Figure 7 only."""
    from src.indexing.chunker import _resolve_table_heading_context

    def u(uid: str, utype: str, text: str, y0: float, y1: float, x1: float = 870) -> dict:
        return {"unit_id": uid, "physical_page_num": 53, "unit_type": utype, "heading_path": None, "content_text": text,
                "bbox_json": {"x0": 130, "y0": y0, "x1": x1, "y1": y1, "coord_space": "norm_1000"}}

    units = [
        u("carry", "text", "DEL actual and budget is primarily due to the ERA support to Ukraine. See Note 12.", 48, 80),
        u("f7", "heading", "Figure 7: Five-year trend analysis - AME net expenditure (£bn)", 98, 112, 670),
        u("f8", "heading", "Figure 8: Five-year trend analysis - AME net expenditure excluding BEAPFF (£bn)", 564, 578),
    ]
    fig7 = {"bbox_json": {"x0": 141, "y0": 120, "x1": 850, "y1": 450, "coord_space": "norm_1000"}}
    fig8 = {"bbox_json": {"x0": 141, "y0": 588, "x1": 850, "y1": 872, "coord_space": "norm_1000"}}
    assert _resolve_table_heading_context(fig7, units)[0] == "Figure 7: Five-year trend analysis - AME net expenditure (£bn)"
    assert _resolve_table_heading_context(fig8, units)[0] == (
        "Figure 8: Five-year trend analysis - AME net expenditure excluding BEAPFF (£bn)")


def test_numbered_section_heading_above_a_top_heading_does_not_count_as_body_text() -> None:
    """Page 209 layout: '19. Provisions' then 'Significant judgements and estimates', both page banners."""
    from src.indexing.chunker import _resolve_table_heading_context

    def u(uid: str, utype: str, text: str, y0: float, y1: float) -> dict:
        return {"unit_id": uid, "physical_page_num": 209, "unit_type": utype, "heading_path": None, "content_text": text,
                "bbox_json": {"x0": 130, "y0": y0, "x1": 870, "y1": y1, "coord_space": "norm_1000"}}

    units = [u("n", "heading", "19. Provisions", 48, 71), u("s", "heading", "Significant judgements and estimates", 82, 99),
             u("b", "text", "Recognition and valuation of provisions relies on professional judgement.", 105, 153),
             u("g", "heading", "Group", 301, 320)]
    table = {"bbox_json": {"x0": 130, "y0": 322, "x1": 870, "y1": 688, "coord_space": "norm_1000"}}
    assert _resolve_table_heading_context(table, units)[0] == "19. Provisions > Significant judgements and estimates > Group"


def _p246_units() -> list[dict]:
    """Page 246 layout: a two-column page whose right column ends early; the left column then has a two-line
    heading ("Other auditor's" + "responsibilities") alone on its rows, docling marks a mid-sentence line as a
    heading, and only the heading's second line is typed as a heading."""
    def u(uid: str, utype: str, text: str, x0: float, y0: float, x1: float, y1: float) -> dict:
        return {"unit_id": uid, "physical_page_num": 246, "unit_type": utype, "heading_path": None, "content_text": text,
                "extraction_run_id": None, "extractor": "docling_table",
                "bbox_json": {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "coord_space": "norm_1000"}}

    return [
        u("l1", "text", "A further description of my responsibilities", 130, 301, 480, 315),
        u("l2", "text", "for the audit of the financial statements is", 130, 317, 480, 329),
        u("l3", "heading", "located on the Financial Reporting", 130, 331, 420, 348),
        u("l4", "text", "Council's website. This description forms part of my certificate.", 130, 350, 460, 395),
        u("h1", "text", "Other auditor's", 130, 412, 310, 428),
        u("h2", "heading", "responsibilities", 130, 434, 310, 453),
        u("l5", "text", "I am required to obtain sufficient appropriate audit evidence.", 130, 460, 480, 598),
        u("r1", "text", "I communicate with those charged with governance.", 510, 301, 870, 340),
        u("r2", "heading", "Report", 510, 345, 620, 365),
        u("r3", "text", "I have no observations to make on these financial statements.", 510, 370, 850, 395),
    ]


def test_lone_heading_does_not_cut_a_column_whose_neighbour_ended_above_it() -> None:
    from src.indexing.chunker import _reading_order

    order = [u["unit_id"] for u in _reading_order(_p246_units())]
    assert order == ["l1", "l2", "l3", "l4", "h1", "h2", "l5", "r1", "r2", "r3"]


def test_lowercase_heading_is_body_text_and_stacked_title_line_joins_the_heading() -> None:
    from uuid import uuid4

    chunks = BGEChunker().chunk_extracted_units(_p246_units(), thread_id=None, source_id=uuid4())
    by_section = {c.metadata_json.get("heading_path"): c.content_text for c in chunks}
    assert "located on the Financial Reporting" not in by_section  # mid-sentence line is not a section
    assert "for the audit of the financial statements is\n\nlocated on" in by_section[None]
    resp = by_section["Other auditor's responsibilities"]
    assert resp.index("I am required to obtain") < resp.index("I communicate")  # right column continues it
    assert "I have no observations" in by_section["Report"]


def test_short_last_paragraph_line_above_a_heading_is_not_joined_to_it() -> None:
    from src.indexing.chunker import _heading_blocks

    def u(utype: str, text: str, y0: float, y1: float) -> dict:
        return {"unit_type": utype, "content_text": text,
                "bbox_json": {"x0": 130, "y0": y0, "x1": 480, "y1": y1, "coord_space": "norm_1000"}}

    # body-height line (13) directly above a taller heading (19): not part of the title
    units = [u("text", "the plan was agreed in full", 400, 413), u("heading", "Next steps", 418, 437)]
    assert _heading_blocks(units) == {}


def test_ocr_capital_i_read_as_l_is_not_a_lowercase_continuation() -> None:
    from src.indexing.chunker import _continues_sentence

    assert _continues_sentence("located on the Financial Reporting")
    assert _continues_sentence("legal framework") and _continues_sentence("including fraud")
    assert not _continues_sentence("ldentifying and assessing potential risks")
    assert not _continues_sentence("Other auditor's")


def test_address_line_above_a_mistyped_postcode_heading_is_not_a_title_line() -> None:
    from src.indexing.chunker import _heading_blocks

    def u(utype: str, text: str, y0: float, y1: float) -> dict:
        return {"unit_type": utype, "content_text": text,
                "bbox_json": {"x0": 129, "y0": y0, "x1": 220, "y1": y1, "coord_space": "norm_1000"}}

    units = [u("text", "Victoria", 355, 368), u("text", "London", 371, 384), u("heading", "SW1W9SP", 388, 399)]
    assert _heading_blocks(units) == {}
