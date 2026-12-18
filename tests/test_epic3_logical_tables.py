"""Epic 3 tests: cross-page logical_tables stitching, heading inheritance, ambiguous protection, and retriever expansion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.db.connection import apply_schema, close_pools, get_connection
from src.db.repository import index_source, verify_readback
from src.extraction.completeness import CompletenessReport
from src.extraction.extractors.base import (
    BBox,
    ExtractedTable,
    ExtractedUnit,
    PageExtractionResult,
)
from src.extraction.router import ExtractionRouter, RoutedPageResult
from src.extraction.table_stitcher import assess_table_continuation, stitch_source_tables
from src.qa.retriever import HybridRetriever


def _make_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        local_only=True,
        ollama_base_url="http://127.0.0.1:39994",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
        job_spool_dir=tmp_path / "spool",
        enable_embedded_worker=False,
    )
    cfg.ensure_directories()
    return cfg


def test_epic3_cross_page_stitching_heading_inheritance_and_retriever_expansion(
    tmp_path: Path,
) -> None:
    cfg = _make_settings(tmp_path)
    pdf_bytes = b"%PDF-1.4\n% synthetic multi-page table test\n%%EOF\n"
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_path = tmp_path / "epic3_multipage.pdf"
    pdf_path.write_bytes(pdf_bytes)

    thread_id = uuid4()
    source_id = uuid4()

    with get_connection(cfg) as setup_conn:
        apply_schema(setup_conn, cfg)

    app = create_app(cfg)
    try:
        with get_connection(cfg) as conn:
            conn.execute(
                "INSERT INTO threads (thread_id, thread_key, subject) VALUES (%s, %s, %s)",
                (str(thread_id), f"epic3-thread-{thread_id}", "Epic 3 cross-page table"),
            )
            conn.execute(
                """
                INSERT INTO sources (
                    source_id, thread_id, email_filename, subject, attachment_filename,
                    raw_bytes_path, sha256, byte_size, physical_page_count, status
                )
                VALUES (%s, %s, 'epic3.eml', 'Epic 3', 'credit_risk.pdf', %s, %s, %s, 2, 'clean')
                """,
                (str(source_id), str(thread_id), str(pdf_path), pdf_sha, len(pdf_bytes)),
            )
            for pnum in (1, 2):
                conn.execute(
                    """
                    INSERT INTO page_manifest (
                        source_id, physical_page_num, page_type, native_text_chars,
                        vector_drawing_count, embedded_image_area_ratio, text_column_count,
                        orientation_angle, mixed_native_image, has_table_signals, status
                    )
                    VALUES (%s, %s, 'scanned', 0, 12, 0.1, 1, 0, FALSE, TRUE, 'pending')
                    """,
                    (str(source_id), pnum),
                )

            p1_routed = RoutedPageResult(
                physical_page_num=1,
                selected_tool="docling_table",
                escalated_to_vlm=False,
                status="completed",
                completeness=CompletenessReport(passed=True, needs_escalation=False, mean_confidence=0.97),
                extraction=PageExtractionResult(
                    physical_page_num=1,
                    extractor="docling_table",
                    extractor_version="docling-table-v1",
                    units=[
                        ExtractedUnit(
                            unit_type="heading",
                            content_text="14. Credit risk exposures",
                            bbox_json=BBox(x0=80, y0=120, x1=600, y1=160, coord_space="image_px", width=1000, height=1000),
                            confidence=0.98,
                            extractor="docling_table",
                        )
                    ],
                    tables=[
                        ExtractedTable(
                            flattened_headers=["In GBPm", "At 31 March 2025", "At 31 March 2024"],
                            rows_json=[
                                ["Equities and investment funds", "633", "608"],
                                ["Debt and fixed income holdings", "5,469", "5,592"],
                            ],
                            markdown_text="| In GBPm | At 31 March 2025 | At 31 March 2024 |\n| --- | --- | --- |\n| Equities and investment funds | 633 | 608 |\n| Debt and fixed income holdings | 5,469 | 5,592 |",
                            detected_unit="GBPm",
                            row_count=2,
                            col_count=3,
                            bbox_json=BBox(x0=80, y0=200, x1=920, y1=840, coord_space="image_px", width=1000, height=1000),
                            confidence=0.97,
                            extractor="docling_table",
                        )
                    ],
                    mean_confidence=0.97,
                ),
            )

            # Page 2 continues at the top with NO heading unit of its own
            p2_routed = RoutedPageResult(
                physical_page_num=2,
                selected_tool="docling_table",
                escalated_to_vlm=False,
                status="completed",
                completeness=CompletenessReport(passed=True, needs_escalation=False, mean_confidence=0.97),
                extraction=PageExtractionResult(
                    physical_page_num=2,
                    extractor="docling_table",
                    extractor_version="docling-table-v1",
                    units=[],
                    tables=[
                        ExtractedTable(
                            flattened_headers=["In GBPm", "At 31 March 2025", "At 31 March 2024"],
                            rows_json=[
                                ["Short-term deposits", "305", "226"],
                                ["Total assets bearing credit risk", "6,583", "6,573"],
                            ],
                            markdown_text="| In GBPm | At 31 March 2025 | At 31 March 2024 |\n| --- | --- | --- |\n| Short-term deposits | 305 | 226 |\n| Total assets bearing credit risk | 6,583 | 6,573 |",
                            detected_unit="GBPm",
                            row_count=2,
                            col_count=3,
                            bbox_json=BBox(x0=80, y0=140, x1=920, y1=420, coord_space="image_px", width=1000, height=1000),
                            confidence=0.97,
                            extractor="docling_table",
                        )
                    ],
                    mean_confidence=0.97,
                ),
            )

            ExtractionRouter._persist_page_result(conn, source_id, p1_routed)
            ExtractionRouter._persist_page_result(conn, source_id, p2_routed)

            index_source(conn, source_id, settings=cfg)
            conn.commit()

            # Check chunks on page 2 inherited section heading and share one logical_table_id
            p2_chunk = conn.execute(
                """
                SELECT content_text, logical_table_id, metadata_json
                FROM chunks
                WHERE source_id = %s AND physical_page_num = 2 AND chunk_type = 'table_row_group'
                """,
                (str(source_id),),
            ).fetchone()
            assert p2_chunk is not None
            assert "[Section: 14. Credit risk exposures]" in p2_chunk["content_text"]
            assert p2_chunk["logical_table_id"] is not None
            assert p2_chunk["metadata_json"]["segment_order"] == 2

            # Retriever hitting Page 1 row expands BOTH Page 1 and Page 2 sibling segments in parent_tables
            retriever = HybridRetriever(settings=cfg, use_reranker=False)
            res = retriever.retrieve(
                conn,
                "Equities and investment funds",
                thread_id=thread_id,
                top_k=1,
                use_reranker=False,
            )
            assert len(res.chunks) == 1
            assert res.chunks[0].physical_page_num == 1
            assert len(res.parent_tables) == 2
            seg_pages = [pt.physical_page_num for pt in res.parent_tables]
            assert seg_pages == [1, 2]
            assert any("6,583" in pt.markdown_text for pt in res.parent_tables)

            rb = verify_readback(conn, thread_id)
            assert rb.passed, rb.errors

        with TestClient(app) as client:
            resp = client.get(f"/api/v1/sources/{source_id}/logical-tables")
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["count"] == 1
            assert data["multi_page_count"] == 1
            lt = data["logical_tables"][0]
            assert lt["start_page_num"] == 1
            assert lt["end_page_num"] == 2
            assert lt["segment_count"] == 2
            assert lt["total_rows"] == 4
            assert lt["stitch_status"] == "auto_linked"
            assert lt["heading_path"] == "14. Credit risk exposures"
            assert lt["segments"][1]["inherited_heading_path"] == "14. Credit risk exposures"
    finally:
        close_pools()
        with get_connection(cfg) as cleanup_conn:
            cleanup_conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(thread_id),))
            cleanup_conn.commit()


def test_epic3_ambiguous_tables_never_auto_merged(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    pdf_bytes = b"%PDF-1.4\n% ambiguous table test\n%%EOF\n"
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_path = tmp_path / "epic3_ambiguous.pdf"
    pdf_path.write_bytes(pdf_bytes)

    # First verify pure scoring places partial/ambiguous continuation in [0.45, 0.75)
    t1 = {
        "table_id": uuid4(),
        "physical_page_num": 1,
        "flattened_headers": ["Item", "FY25", "FY24"],
        "rows_json": [["Cash", "100", "90"], ["Total cash", "100", "90"]],
        "detected_unit": "GBPm",
        "col_count": 3,
        "bbox_json": {"x0": 80, "y0": 200, "x1": 900, "y1": 750, "coord_space": "image_px", "width": 1000, "height": 1000},
    }
    t2 = {
        "table_id": uuid4(),
        "physical_page_num": 2,
        "flattened_headers": ["Item", "FY25", "FY24"],
        "rows_json": [["Payables", "40", "35"]],
        "detected_unit": "GBPm",
        "col_count": 3,
        "bbox_json": {"x0": 80, "y0": 180, "x1": 900, "y1": 500, "coord_space": "image_px", "width": 1000, "height": 1000},
    }
    # Same schema/headers/unit cleanly, BUT t1 ended with "Total cash" (-0.22) => score 0.66 => ambiguous!
    assessment = assess_table_continuation(t1, t2, [], [])
    assert assessment.decision == "ambiguous"
    assert 0.45 <= assessment.score < 0.75

    thread_id = uuid4()
    source_id = uuid4()
    with get_connection(cfg) as setup_conn:
        apply_schema(setup_conn, cfg)

    try:
        with get_connection(cfg) as conn:
            conn.execute(
                "INSERT INTO threads (thread_id, thread_key, subject) VALUES (%s, %s, %s)",
                (str(thread_id), f"epic3-ambig-{thread_id}", "Ambiguous table test"),
            )
            conn.execute(
                """
                INSERT INTO sources (
                    source_id, thread_id, email_filename, subject, attachment_filename,
                    raw_bytes_path, sha256, byte_size, physical_page_count, status
                )
                VALUES (%s, %s, 'ambig.eml', 'Ambiguous', 'ambig.pdf', %s, %s, %s, 2, 'clean')
                """,
                (str(source_id), str(thread_id), str(pdf_path), pdf_sha, len(pdf_bytes)),
            )
            for pnum in (1, 2):
                conn.execute(
                    """
                    INSERT INTO page_manifest (
                        source_id, physical_page_num, page_type, native_text_chars,
                        vector_drawing_count, embedded_image_area_ratio, text_column_count,
                        orientation_angle, mixed_native_image, has_table_signals, status
                    )
                    VALUES (%s, %s, 'scanned', 0, 10, 0.1, 1, 0, FALSE, TRUE, 'pending')
                    """,
                    (str(source_id), pnum),
                )

            p1 = RoutedPageResult(
                physical_page_num=1,
                selected_tool="docling_table",
                escalated_to_vlm=False,
                status="completed",
                completeness=CompletenessReport(passed=True, needs_escalation=False, mean_confidence=0.95),
                extraction=PageExtractionResult(
                    physical_page_num=1,
                    extractor="docling_table",
                    extractor_version="docling-table-v1",
                    units=[],
                    tables=[
                        ExtractedTable(
                            flattened_headers=["Item", "FY25", "FY24"],
                            rows_json=[["Cash", "100", "90"], ["Total cash", "100", "90"]],
                            markdown_text="| Item | FY25 | FY24 |\n| --- | --- | --- |\n| Cash | 100 | 90 |\n| Total cash | 100 | 90 |",
                            detected_unit="GBPm",
                            row_count=2,
                            col_count=3,
                            bbox_json=BBox(x0=80, y0=200, x1=900, y1=750, coord_space="image_px", width=1000, height=1000),
                            confidence=0.95,
                            extractor="docling_table",
                        )
                    ],
                    mean_confidence=0.95,
                ),
            )
            p2 = RoutedPageResult(
                physical_page_num=2,
                selected_tool="docling_table",
                escalated_to_vlm=False,
                status="completed",
                completeness=CompletenessReport(passed=True, needs_escalation=False, mean_confidence=0.95),
                extraction=PageExtractionResult(
                    physical_page_num=2,
                    extractor="docling_table",
                    extractor_version="docling-table-v1",
                    units=[],
                    tables=[
                        ExtractedTable(
                            flattened_headers=["Item", "FY25", "FY24"],
                            rows_json=[["Payables", "40", "35"]],
                            markdown_text="| Item | FY25 | FY24 |\n| --- | --- | --- |\n| Payables | 40 | 35 |",
                            detected_unit="GBPm",
                            row_count=1,
                            col_count=3,
                            bbox_json=BBox(x0=80, y0=180, x1=900, y1=500, coord_space="image_px", width=1000, height=1000),
                            confidence=0.95,
                            extractor="docling_table",
                        )
                    ],
                    mean_confidence=0.95,
                ),
            )
            ExtractionRouter._persist_page_result(conn, source_id, p1)
            ExtractionRouter._persist_page_result(conn, source_id, p2)

            report = stitch_source_tables(conn, source_id)
            conn.commit()

            assert report.total_physical_tables == 2
            assert report.total_logical_tables == 2
            assert report.multi_page_logical_tables == 0
            assert report.ambiguous_flagged == 1

            lt_rows = conn.execute(
                "SELECT start_page_num, stitch_status, stitch_confidence FROM logical_tables WHERE source_id = %s ORDER BY start_page_num",
                (str(source_id),),
            ).fetchall()
            assert len(lt_rows) == 2
            assert lt_rows[1]["stitch_status"] == "needs_review"

            vf_rows = conn.execute(
                "SELECT finding_code, physical_page_num FROM validation_findings WHERE source_id = %s AND finding_code = 'ambiguous_table_continuation'",
                (str(source_id),),
            ).fetchall()
            assert len(vf_rows) == 1
            assert vf_rows[0]["physical_page_num"] == 2
    finally:
        close_pools()
        with get_connection(cfg) as cleanup_conn:
            cleanup_conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(thread_id),))
            cleanup_conn.commit()


def test_table_without_heading_above_inherits_previous_page_heading(tmp_path: Path) -> None:
    """Financial.pdf p201: the credit-rating table sits at the top of the page, under 'Credit risk - Pool Re'
    printed on p200. With no heading above it on its own page it got heading_path=None and could not be
    found by topic. It must carry the last heading of the previous page."""
    cfg = _make_settings(tmp_path)
    pdf_bytes = b"%PDF-1.4\n% heading carry-over test\n%%EOF\n"
    pdf_path = tmp_path / "carry.pdf"
    pdf_path.write_bytes(pdf_bytes)
    thread_id, source_id = uuid4(), uuid4()
    with get_connection(cfg) as setup_conn:
        apply_schema(setup_conn, cfg)

    def box(y0: float, y1: float) -> BBox:
        return BBox(x0=100, y0=y0, x1=900, y1=y1, coord_space="norm_1000", width=1000, height=1000)

    def page(pnum: int, units: list[ExtractedUnit], headers: list[str], rows: list[list[str]], tbox: BBox) -> RoutedPageResult:
        md = "| " + " | ".join(headers) + " |"
        table = ExtractedTable(flattened_headers=headers, rows_json=rows, markdown_text=md, row_count=len(rows),
                               col_count=len(headers), bbox_json=tbox, confidence=0.95, extractor="vision_llm")
        return RoutedPageResult(
            physical_page_num=pnum, selected_tool="vision_llm", escalated_to_vlm=True, status="completed",
            completeness=CompletenessReport(passed=True, needs_escalation=False, mean_confidence=0.95),
            extraction=PageExtractionResult(physical_page_num=pnum, extractor="vision_llm", extractor_version="v",
                                            units=units, tables=[table], mean_confidence=0.95))

    with get_connection(cfg) as conn:
        conn.execute("INSERT INTO threads (thread_id, thread_key, subject) VALUES (%s, %s, %s)",
                     (str(thread_id), f"carry-{thread_id}", "carry"))
        conn.execute(
            """INSERT INTO sources (source_id, thread_id, email_filename, subject, attachment_filename,
                   raw_bytes_path, sha256, byte_size, physical_page_count, status)
               VALUES (%s, %s, 'c.eml', 'c', 'c.pdf', %s, %s, %s, 2, 'clean')""",
            (str(source_id), str(thread_id), str(pdf_path), hashlib.sha256(pdf_bytes).hexdigest(), len(pdf_bytes)))
        for pnum in (1, 2):
            conn.execute(
                """INSERT INTO page_manifest (source_id, physical_page_num, page_type, native_text_chars, vector_drawing_count,
                       embedded_image_area_ratio, text_column_count, orientation_angle, mixed_native_image, has_table_signals, status)
                   VALUES (%s, %s, 'scanned', 0, 10, 0.1, 1, 0, FALSE, TRUE, 'pending')""", (str(source_id), pnum))
        p1_units = [
            ExtractedUnit(unit_type="heading", content_text="Currency risk - Pool Re", bbox_json=box(100, 115), confidence=0.95, extractor="vision_llm"),
            ExtractedUnit(unit_type="heading", content_text="Credit risk - Pool Re", bbox_json=box(500, 515), confidence=0.95, extractor="vision_llm"),
            ExtractedUnit(unit_type="text", content_text="The total exposure to credit risk was 6,583m.", bbox_json=box(520, 560), confidence=0.95, extractor="vision_llm"),
        ]
        ExtractionRouter._persist_page_result(conn, source_id, page(1, p1_units, ["In m", "2025", "2024"], [["Cash", "42", "46"]], box(600, 800)))
        ExtractionRouter._persist_page_result(conn, source_id, page(
            2, [ExtractedUnit(unit_type="text", content_text="Single counterparty exposure was 1.38%.", bbox_json=box(400, 430), confidence=0.95, extractor="vision_llm")],
            ["In m", "2025", "2025 %", "2024", "2024 %"], [["AAA", "940", "14%", "1,152", "18%"]], box(60, 350)))
        stitch_source_tables(conn, source_id)
        conn.commit()
        row = conn.execute(
            """SELECT ts.inherited_heading_path FROM structured_tables st JOIN table_segments ts ON ts.table_id = st.table_id
               WHERE st.source_id = %s AND st.physical_page_num = 2""", (str(source_id),)).fetchone()
    close_pools()
    assert row is not None and "Credit risk - Pool Re" in (row["inherited_heading_path"] or "")


def _stitch_table(page: int, headers: list[str], rows: list[list[str]], y0: float, y1: float, unit: str | None = None,
                  title: str | None = None) -> dict:
    return {"table_id": uuid4(), "physical_page_num": page, "flattened_headers": headers, "rows_json": rows,
            "detected_unit": unit, "table_title": title, "col_count": len(headers),
            "bbox_json": {"x0": 80, "y0": y0, "x1": 900, "y1": y1, "coord_space": "image_px", "width": 1000, "height": 1000}}


def _unit(text: str, y0: float, y1: float, unit_type: str = "text") -> dict:
    return {"content_text": text, "unit_type": unit_type,
            "bbox_json": {"x0": 80, "y0": y0, "x1": 900, "y1": y1, "coord_space": "image_px", "width": 1000, "height": 1000}}


def test_subtotal_at_page_foot_links_only_when_nothing_starts_a_new_table() -> None:
    """A section subtotal at a page foot ('Total Resource DEL') does not end a table that the next page continues with
    the same headers and nothing in between; a note heading in the next page's top margin still separates them,
    while a running header repeated on many pages does not."""
    from src.extraction.table_stitcher import running_margin_texts

    headers = ["In £m", "2023-24", "2024-25"]
    prev = _stitch_table(1, headers, [["Resource DEL", "", ""], ["Core Treasury", "231", "247"],
                                      ["Total Resource DEL", "340", "427"]], 600, 860, unit="£m")
    nxt = _stitch_table(2, headers, [["Resource AME", "", ""], ["Provisions", "(193)", "-"],
                                     ["Total Resource AME", "34,606", "40,628"]], 50, 400, unit="£m")
    running = _unit("Annexes", 18, 34, "heading")
    pages = {p: [_unit("Annexes", 18, 34, "heading")] for p in range(1, 5)}
    texts = running_margin_texts(pages)
    assert texts == frozenset({"annexes"})

    linked = assess_table_continuation(prev, nxt, [], [running], running_texts=texts)
    assert linked.decision == "auto_link" and "subtotal_at_page_foot" in linked.reasons

    note_heading = _unit("9. Trade and other payables", 20, 40, "heading")
    separate = assess_table_continuation(prev, nxt, [], [running, note_heading], running_texts=texts,
                                         prev_heading="8. Cash", next_heading="9. Trade and other payables")
    assert separate.decision == "separate" and "prev_ended_with_total" in separate.reasons

    retitled = assess_table_continuation({**prev, "table_title": "Resource"}, {**nxt, "table_title": "Capital"}, [],
                                         [running], running_texts=texts)
    assert retitled.decision != "auto_link"


def test_unit_change_between_row_blocks_does_not_split_a_table() -> None:
    """A table with a unit per row block (MWh / tonnes / £'000) keeps going on the next page with another block."""
    years = ["2017-18", "2021-22", "2022-23", "2023-24", "2024-25"]
    prev = _stitch_table(1, ["Unit / Category", *years], [["Gas", "36", "15", "76", "79", "84"]], 500, 860,
                         unit="mwh / tonnes co2e")
    nxt = _stitch_table(2, ["£'000", *years], [["Total related energy use", "1,183", "785", "967", "990", "986"]], 50, 200,
                        unit="£'000")
    a = assess_table_continuation(prev, nxt, [], [_unit("Annexes", 18, 34)], running_texts=frozenset({"annexes"}))
    assert a.decision == "auto_link" and any(r.startswith("unit_per_block") for r in a.reasons)
    single_unit = assess_table_continuation({**prev, "detected_unit": "mwh"}, nxt, [], [_unit("Annexes", 18, 34)],
                                            running_texts=frozenset({"annexes"}))
    assert single_unit.decision != "auto_link"
