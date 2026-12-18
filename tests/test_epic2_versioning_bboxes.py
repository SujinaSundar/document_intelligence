"""Epic 2 tests: immutable extraction versioning, validation_findings, direct table bbox_json, rollback, and AI cost rate card."""

from __future__ import annotations

import hashlib
import shutil
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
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
from src.telemetry import estimate_cost_usd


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


def test_epic2_cost_rate_card() -> None:
    assert estimate_cost_usd("gemini", "gemini-3.5-flash-lite", 1_000_000, 1_000_000) == Decimal("0.500000")
    assert estimate_cost_usd("gemini", "models/gemini-2.5-flash", 100_000, 50_000) == Decimal("0.155000")
    assert estimate_cost_usd("local", "BAAI/bge-base-en-v1.5", 500_000, 0) == Decimal("0.000000")
    assert estimate_cost_usd("ollama", "qwen2.5vl:7b", 500_000, 200_000) == Decimal("0.000000")


def test_epic2_versioning_findings_bboxes_and_rollback(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    pdf_bytes = b"%PDF-1.4\n1 0 obj <<>> endobj\ntrailer <<>>\n%%EOF\n"
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_path = tmp_path / "synthetic_epic2.pdf"
    pdf_path.write_bytes(pdf_bytes)

    thread_id = uuid4()
    source_id = uuid4()

    with get_connection(cfg) as setup_conn:
        apply_schema(setup_conn, cfg)

    app = create_app(cfg)
    try:
        with get_connection(cfg) as conn:
            conn.execute(
                """
                INSERT INTO threads (thread_id, thread_key, subject)
                VALUES (%s, %s, %s)
                """,
                (str(thread_id), f"epic2-test-{thread_id}", "Epic 2 versioning test"),
            )
            conn.execute(
                """
                INSERT INTO sources (
                    source_id, thread_id, email_filename, subject, attachment_filename,
                    raw_bytes_path, sha256, byte_size, physical_page_count, status
                )
                VALUES (%s, %s, 'epic2_test.eml', 'Epic 2 versioning test', 'epic2_sample.pdf', %s, %s, %s, 1, 'clean')
                """,
                (str(source_id), str(thread_id), str(pdf_path), pdf_sha, len(pdf_bytes)),
            )
            conn.execute(
                """
                INSERT INTO page_manifest (
                    source_id, physical_page_num, page_type, native_text_chars,
                    vector_drawing_count, embedded_image_area_ratio, text_column_count,
                    orientation_angle, mixed_native_image, has_table_signals, status
                )
                VALUES (%s, 1, 'scanned', 0, 20, 0.2, 1, 0, FALSE, TRUE, 'pending')
                """,
                (str(source_id),),
            )

            # Persist v1 with a finding and direct table bbox_json
            v1_table_box = BBox(x0=100, y0=200, x1=900, y1=600, coord_space="image_px", width=1000, height=1200)
            v1_unit = ExtractedUnit(
                unit_type="text",
                heading_path="Section V1",
                content_text="Baseline v1 revenue is 120m GBP.",
                bbox_json=BBox(x0=100, y0=80, x1=800, y1=150, coord_space="image_px", width=1000, height=1200),
                confidence=0.81,
                extractor="docling_table",
            )
            v1_table = ExtractedTable(
                table_title="V1 Summary",
                flattened_headers=["Metric", "FY25"],
                rows_json=[["Revenue", "120m"]],
                markdown_text="| Metric | FY25 |\n| --- | --- |\n| Revenue | 120m |",
                detected_unit="GBP",
                row_count=1,
                col_count=2,
                bbox_json=v1_table_box,
                confidence=0.81,
                extractor="docling_table",
            )
            v1_routed = RoutedPageResult(
                physical_page_num=1,
                selected_tool="docling_table",
                escalated_to_vlm=False,
                status="partially_completed",
                completeness=CompletenessReport(
                    passed=False,
                    needs_escalation=True,
                    reasons=["low_mean_confidence:0.810", "uncovered_text_strips:1"],
                    ink_coverage_ratio=0.12,
                    extracted_bbox_coverage=0.75,
                    extracted_chars=50,
                    mean_confidence=0.81,
                    uncovered_text_strips=[[620, 680]],
                ),
                extraction=PageExtractionResult(
                    physical_page_num=1,
                    extractor="docling_table",
                    extractor_version="docling-table-v1",
                    units=[v1_unit],
                    tables=[v1_table],
                    mean_confidence=0.81,
                ),
            )
            run_v1 = ExtractionRouter._persist_page_result(conn, source_id, v1_routed, notes="initial v1")

            # Persist v2 (simulating escalation / re-extraction) — v1 must remain intact!
            v2_table_box = BBox(x0=110, y0=210, x1=910, y1=650, coord_space="image_px", width=1000, height=1200)
            v2_unit = ExtractedUnit(
                unit_type="text",
                heading_path="Section V2",
                content_text="Escalated v2 revenue is 125m GBP including Annex B.",
                bbox_json=BBox(x0=100, y0=80, x1=820, y1=160, coord_space="image_px", width=1000, height=1200),
                confidence=0.98,
                extractor="vision_llm",
            )
            v2_table = ExtractedTable(
                table_title="V2 Summary",
                flattened_headers=["Metric", "FY25"],
                rows_json=[["Revenue", "125m"]],
                markdown_text="| Metric | FY25 |\n| --- | --- |\n| Revenue | 125m |",
                detected_unit="GBP",
                row_count=1,
                col_count=2,
                bbox_json=v2_table_box,
                confidence=0.98,
                extractor="vision_llm",
            )
            v2_routed = RoutedPageResult(
                physical_page_num=1,
                selected_tool="docling_table->vision_llm",
                escalated_to_vlm=True,
                status="escalated",
                completeness=CompletenessReport(
                    passed=True,
                    needs_escalation=False,
                    reasons=[],
                    ink_coverage_ratio=0.12,
                    extracted_bbox_coverage=0.95,
                    extracted_chars=65,
                    mean_confidence=0.98,
                ),
                extraction=PageExtractionResult(
                    physical_page_num=1,
                    extractor="vision_llm",
                    extractor_version="gemini-vlm-v2",
                    units=[v2_unit],
                    tables=[v2_table],
                    mean_confidence=0.98,
                ),
            )
            run_v2 = ExtractionRouter._persist_page_result(conn, source_id, v2_routed, notes="vlm v2")

            # Partial unique index enforces at most 1 current run per (source_id, physical_page_num)
            conn.execute("SAVEPOINT sp_uniq")
            with pytest.raises(psycopg.errors.UniqueViolation):
                conn.execute(
                    """
                    INSERT INTO extraction_runs (
                        source_id, physical_page_num, version_num, selected_tool, status, is_current
                    )
                    VALUES (%s, 1, 99, 'rogue', 'completed', TRUE)
                    """,
                    (str(source_id),),
                )
            conn.execute("ROLLBACK TO SAVEPOINT sp_uniq")

            # Build chunks for v2 and ensure disk extraction cache dir has ZERO files
            index_source(conn, source_id, settings=cfg)
            conn.commit()

        if cfg.extraction_cache_dir.exists():
            shutil.rmtree(cfg.extraction_cache_dir)
        cfg.extraction_cache_dir.mkdir(parents=True, exist_ok=True)

        with TestClient(app) as client:
            ver_resp = client.get(f"/api/v1/sources/{source_id}/pages/1/versions")
            assert ver_resp.status_code == 200, ver_resp.text
            ver_data = ver_resp.json()
            assert len(ver_data["versions"]) == 2
            assert ver_data["versions"][0]["run_id"] == str(run_v2)
            assert ver_data["versions"][0]["is_current"] is True
            assert ver_data["versions"][1]["run_id"] == str(run_v1)
            assert ver_data["versions"][1]["is_current"] is False
            assert ver_data["versions"][1]["superseded_by_run_id"] == str(run_v2)
            assert len(ver_data["validation_findings"]) == 2
            assert all(f["resolved"] is True for f in ver_data["validation_findings"])

            # /inspect must return v2 unit & table + direct DB bbox_json even with empty disk cache
            insp_v2 = client.get(f"/api/sources/{source_id}/pages/1/inspect")
            assert insp_v2.status_code == 200, insp_v2.text
            insp_v2_data = insp_v2.json()
            assert insp_v2_data["page_manifest"]["current_run_id"] == str(run_v2)
            assert len(insp_v2_data["extracted_units"]) == 1
            assert "125m" in insp_v2_data["extracted_units"][0]["content_text"]
            assert len(insp_v2_data["structured_tables"]) == 1
            assert insp_v2_data["structured_tables"][0]["table_title"] == "V2 Summary"
            assert insp_v2_data["structured_tables"][0]["norm_box"] is not None
            assert pytest.approx(insp_v2_data["structured_tables"][0]["norm_box"]["x0"], rel=1e-3) == 0.11

            # Non-destructive rollback to v1
            rb_resp = client.post(
                f"/api/v1/sources/{source_id}/pages/1/rollback",
                json={"run_id": str(run_v1)},
            )
            assert rb_resp.status_code == 200, rb_resp.text
            rb_data = rb_resp.json()
            assert rb_data["restored_run_id"] == str(run_v1)
            assert rb_data["version_num"] == 1
            assert rb_data["restored_units"] == 1
            assert rb_data["restored_tables"] == 1
            assert rb_data["reindexed_chunks"] >= 2

            insp_v1 = client.get(f"/api/sources/{source_id}/pages/1/inspect")
            assert insp_v1.status_code == 200
            insp_v1_data = insp_v1.json()
            assert insp_v1_data["page_manifest"]["current_run_id"] == str(run_v1)
            assert "120m" in insp_v1_data["extracted_units"][0]["content_text"]
            assert insp_v1_data["structured_tables"][0]["table_title"] == "V1 Summary"
            assert pytest.approx(insp_v1_data["structured_tables"][0]["norm_box"]["x0"], rel=1e-3) == 0.10
            assert all(c["chunk_type"] in {"prose", "table_row_group"} for c in insp_v1_data["stored_chunks"])

        with get_connection(cfg) as verify_conn:
            chunk_runs = verify_conn.execute(
                "SELECT DISTINCT extraction_run_id FROM chunks WHERE source_id = %s",
                (str(source_id),),
            ).fetchall()
            assert [str(r["extraction_run_id"]) for r in chunk_runs] == [str(run_v1)]
            rb = verify_readback(verify_conn, thread_id)
            assert rb.passed, rb.errors
    finally:
        close_pools()
        with get_connection(cfg) as cleanup_conn:
            cleanup_conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(thread_id),))
            cleanup_conn.commit()


def test_failing_vision_reread_does_not_replace_a_passing_vision_read(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    with get_connection(cfg) as setup_conn:
        apply_schema(setup_conn, cfg)
    thread_id, source_id = uuid4(), uuid4()

    def routed(tool: str, passed: bool, text: str, cov: float) -> RoutedPageResult:
        ex = tool.rsplit("->", 1)[-1]
        unit = ExtractedUnit(unit_type="text", content_text=text, confidence=0.95, extractor=ex,
                             bbox_json=BBox(x0=100, y0=80, x1=800, y1=150, coord_space="image_px", width=1000, height=1200))
        return RoutedPageResult(
            physical_page_num=1, selected_tool=tool, escalated_to_vlm="vision_llm" in tool,
            status=("escalated" if "vision_llm" in tool else "completed") if passed else "partially_completed",
            completeness=CompletenessReport(passed=passed, needs_escalation=not passed,
                                            reasons=[] if passed else ["incomplete_bbox_coverage"], ink_coverage_ratio=0.1,
                                            extracted_bbox_coverage=cov, extracted_chars=len(text), mean_confidence=0.95),
            extraction=PageExtractionResult(physical_page_num=1, extractor=ex, extractor_version="v", units=[unit]))

    with get_connection(cfg) as conn:
        conn.execute("INSERT INTO threads (thread_id, thread_key, subject) VALUES (%s, %s, 'keep better read')",
                     (str(thread_id), f"keep-{thread_id}"))
        conn.execute(
            """INSERT INTO sources (source_id, thread_id, email_filename, subject, attachment_filename, raw_bytes_path,
                   sha256, byte_size, physical_page_count, status)
               VALUES (%s, %s, 'k.eml', 'k', 'k.pdf', 'in_mem', %s, 1, 1, 'clean')""",
            (str(source_id), str(thread_id), uuid4().hex * 2))
        conn.execute(
            """INSERT INTO page_manifest (source_id, physical_page_num, page_type, native_text_chars, vector_drawing_count,
                   embedded_image_area_ratio, text_column_count, orientation_angle, mixed_native_image, has_table_signals, status)
               VALUES (%s, 1, 'scanned', 0, 0, 0, 1, 0, FALSE, FALSE, 'pending')""", (str(source_id),))

        good = ExtractionRouter._persist_page_result(conn, source_id, routed("docling_table->vision_llm", True, "all of it", 0.9))
        worse = ExtractionRouter._persist_page_result(conn, source_id, routed("docling_table->vision_llm", False, "less", 0.36))
        cur = conn.execute("SELECT run_id FROM extraction_runs WHERE source_id=%s AND is_current", (str(source_id),)).fetchone()
        assert str(cur["run_id"]) == str(good)
        kept = conn.execute("SELECT is_current, notes FROM extraction_runs WHERE run_id=%s", (str(worse),)).fetchone()
        assert kept["is_current"] is False and "kept current run" in kept["notes"]
        pm = conn.execute("SELECT status, current_run_id FROM page_manifest WHERE source_id=%s", (str(source_id),)).fetchone()
        assert pm["status"] == "escalated" and str(pm["current_run_id"]) == str(good)
        assert conn.execute("SELECT count(*) n FROM validation_findings WHERE run_id=%s", (str(worse),)).fetchone()["n"] == 0

        # vision unavailable: the failing OCR fallback does not replace the vision read either
        fallback = ExtractionRouter._persist_page_result(conn, source_id, routed("docling_table", False, "ocr", 0.5))
        cur = conn.execute("SELECT run_id FROM extraction_runs WHERE source_id=%s AND is_current", (str(source_id),)).fetchone()
        assert str(cur["run_id"]) == str(good) != str(fallback)

        # a stored vision 'pass' whose table totals do not add up is stale: a new failing vision read replaces it
        conn.execute(
            """INSERT INTO structured_tables (source_id, physical_page_num, table_title, flattened_headers, rows_json,
                   markdown_text, row_count, col_count, extraction_run_id)
               VALUES (%s, 1, 'T', '["Row","A","B"]', '[["x","1","4"],["y","2","5"],["Total","9","9"]]', '', 3, 3, %s)""",
            (str(source_id), str(good)))
        regood = ExtractionRouter._persist_page_result(conn, source_id, routed("docling_table->vision_llm", False, "new", 0.4))
        cur = conn.execute("SELECT run_id FROM extraction_runs WHERE source_id=%s AND is_current", (str(source_id),)).fetchone()
        assert str(cur["run_id"]) == str(regood)
        good = regood

        # a passing OCR read is replaced: the router only escalates when that read fails today's checks
        conn.execute("UPDATE extraction_runs SET selected_tool='docling_table' WHERE run_id=%s", (str(good),))
        newer = ExtractionRouter._persist_page_result(conn, source_id, routed("docling_table->vision_llm", False, "vlm", 0.4))
        cur = conn.execute("SELECT run_id FROM extraction_runs WHERE source_id=%s AND is_current", (str(source_id),)).fetchone()
        assert str(cur["run_id"]) == str(newer)
        conn.rollback()
