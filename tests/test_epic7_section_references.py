"""Cross-references between sections ("Note 10", "Annex C", a statement's Note column) and how retrieval follows them.
Financial.pdf Q10: the SoFP row "Net pension asset | 10" and Note 10's "included in Annex C" pointed at the tables that
reconcile the pension asset, but search never retrieved them, so the answer could not reconcile anything."""

from __future__ import annotations

import json
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

from src.config import Settings
from src.db.connection import get_connection
from src.indexing.references import (
    annex_labels,
    note_column_refs,
    note_labels,
    resolve_section,
    section_runs,
    subnote_pages,
)

# Financial.pdf layout in miniature: a ministers' list numbered 1.-7., the notes 1.-12. (11 unread by OCR),
# the annexes A-C, then a second set of accounts numbered 1.-4.
HEADINGS = [
    (61, "1. Rachel Reeves MP"), (61, "2. Darren Jones MP"), (62, "7. Torsten Bell MP"),
    (148, "1. Statement of accounting policies > 1.3 Basis of consolidation"), (156, "2. Income"),
    (162, "9. Trade and other payables"), (164, "10. Net pension asset > Defined benefit schemes"),
    (172, "12. Loans and investment securities"),
    (219, "Annex A: Additional spending data"), (224, "Annexes > Annex B: Sustainability"),
    (231, "Annex C: UKAR Retirements benefit assets and obligations"),
    (249, "1. Statement of accounting policies"), (250, "2. Net fine income"), (251, "4. Balance"),
]


def test_reference_labels_in_text_and_note_columns() -> None:
    assert note_labels("see Note 27 - Prior period restatements") == [("27", None)]
    assert note_labels("Notes 7, 9 and 11-13 apply") == [("7", None), ("9", None), ("11", None), ("13", None), ("12", None)]
    assert note_labels("listed at Note 1.3 to the financial statements") == [("1", "1.3")]
    assert note_labels("The notes on pages 147 to 215 form part of these accounts") == []
    assert annex_labels("disclosures have been included in Annex C of this document") == ["C"]
    refs = note_column_refs(["In £m", "Note", "2025"], [["Net pension asset", "10", "351"], ["Lease liabilities", "", "(10)"],
                                                        ["Commitments", "12.2", "(753)"], ["General fund", "SoCTE", "1"]])
    assert refs == [("Net pension asset", "10"), ("Commitments", "12")]


def test_reference_resolves_to_the_nearest_matching_numbering_run() -> None:
    runs = section_runs(HEADINGS)
    assert [len(r) for r in runs["note"]] == [3, 5, 3]  # ministers, notes, second accounts
    # statement p144 -> the notes that follow it, not the ministers' "7." nor the second accounts' "2."
    assert resolve_section(runs, "note", "10", 144, 254).start_page == 164
    assert resolve_section(runs, "note", "2", 144, 254).start_page == 156
    assert resolve_section(runs, "note", "2", 248, 254).start_page == 250
    # a section ends before the next heading, but never runs on for more than 4 pages (note 11 was not read)
    sec = resolve_section(runs, "note", "10", 144, 254)
    assert (sec.start_page, sec.end_page) == (164, 167)
    assert resolve_section(runs, "note", "9", 144, 254).end_page == 163
    assert resolve_section(runs, "annex", "C", 165, 254).start_page == 231
    # 'Note 1.3' on a narrative page nearer the ministers' list still goes to the notes, which have a 1.3 heading
    subs = subnote_pages(HEADINGS)
    assert resolve_section(runs, "note", "1", 50, 254, sub_pages=subs["1.3"]).start_page == 148
    assert resolve_section(runs, "note", "11", 144, 254) is None  # a heading nobody read is not guessed


def test_retrieval_follows_references_to_the_tables_of_the_named_sections(tmp_path: Path) -> None:
    from src.db.repository import create_source_record, resolve_or_create_thread, upsert_thread_messages
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.indexing.references import build_source_references
    from src.intake.email_parser import ExtractedAttachment, parse_eml_bytes
    from src.qa.retriever import HybridRetriever, RetrievedChunk

    settings = Settings(local_only=True, data_dir=tmp_path, raw_attachments_dir=tmp_path / "raw",
                        quarantine_dir=tmp_path / "quarantine")
    eml = EmailMessage()
    eml["Message-ID"] = f"<xref-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Audit <audit@example.com>"
    eml["Subject"] = "Pension reconciliation"
    eml["Date"] = "Mon, 14 Dec 2026 09:00:00 +0000"
    eml.set_content("Reconcile the net pension asset.")
    parsed = parse_eml_bytes(eml.as_bytes(), "xref.eml")

    tid = None
    with get_connection(settings) as conn:
        try:
            tid = resolve_or_create_thread(conn, parsed)
            upsert_thread_messages(conn, tid, parsed.messages)
            att = ExtractedAttachment(filename="accounts.pdf", content_type="application/pdf", raw_bytes=b"%PDF-1.4-x",
                                      sha256=("xrf" + uuid4().hex * 2)[:64], byte_size=10)
            sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")

            def _table(page: int, headers: list[str], rows: list[list[str]]) -> str:
                md = "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                                *("| " + " | ".join(r) + " |" for r in rows)])
                return str(conn.execute(
                    "INSERT INTO structured_tables (source_id, physical_page_num, flattened_headers, rows_json, markdown_text)"
                    " VALUES (%s, %s, %s, %s, %s) RETURNING table_id",
                    (str(sid), page, json.dumps(headers), json.dumps(rows), md),
                ).fetchone()["table_id"])

            sofp = _table(10, ["In £m", "Note", "2025"], [["Trade and other payables", "9", "(7,147)"],
                                                          ["Net pension asset", "10", "351"]])
            payables = _table(18, ["In £m", "2025"], [["Trade payables", "(7,147)"]])
            note10 = _table(20, ["In £m", "2025"], [["Pension plan assets balance at 31 March", "1,279"],
                                                    ["Defined benefit pension obligations", "(928)"]])
            annex = _table(31, ["£m", "B&B", "NRAM"], [["Pension net defined benefit assets", "246.1", "118.2"]])

            def _chunk(page: int, heading: str, text: str, table: str | None = None) -> ChunkRecord:
                return ChunkRecord(chunk_id=uuid4(), thread_id=tid, source_id=sid, physical_page_num=page,
                                   chunk_type="table_row_group" if table else "prose", token_count=20,
                                   parent_table_id=table, content_text=f"[Section: {heading}]\n{text}",
                                   metadata_json={"heading_path": heading})

            c_sofp = _chunk(10, "Statement of Financial Position", "| Net pension asset | 10 | 351 |", sofp)
            c_note10 = _chunk(20, "10. Net pension asset", "Details of these schemes are included in Annex C.")
            chunks = [
                c_sofp, c_note10,
                _chunk(18, "9. Trade and other payables", "Payables", payables),
                _chunk(20, "10. Net pension asset", "| Pension plan assets | 1,279 |", note10),
                _chunk(30, "Annex C: Pension schemes", "Introduction to the pension schemes"),
                _chunk(31, "Annex C: Pension schemes", "| Net defined benefit assets | 246.1 |", annex),
            ]
            BGEEmbedder(settings=settings).index_chunks(conn, chunks, source_id=sid, thread_id=tid)
            assert build_source_references(conn, sid) == 3  # two Note-column rows + "Annex C"

            def _retrieved(c: ChunkRecord) -> RetrievedChunk:
                return RetrievedChunk(chunk_id=c.chunk_id, chunk_type=c.chunk_type, physical_page_num=c.physical_page_num,
                                      parent_table_id=c.parent_table_id, content_text=c.content_text)

            got = HybridRetriever(settings=settings)._fetch_referenced_tables(
                conn, "Reconcile the net pension asset", [_retrieved(c_sofp), _retrieved(c_note10)], {})
            by_id = {str(t.table_id): t for t in got}
            assert note10 in by_id and annex in by_id  # SoFP row -> Note 10 table; Note 10 text -> Annex C table
            assert payables not in by_id  # the payables row is not what the question is about
            assert by_id[note10].referenced_from_chunk_id == c_sofp.chunk_id
            assert by_id[annex].referenced_from_chunk_id == c_note10.chunk_id
            assert by_id[annex].citable_chunk_id is not None  # the model can cite it
        finally:
            if tid is not None:
                conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(tid),))
                conn.commit()
