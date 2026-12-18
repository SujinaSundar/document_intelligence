"""Dry-run the chunker on the DB's current extraction for every PDF source (no DB writes, no embedding).

usage: python gpu_run/chunk_snapshot.py out.json
"""
import json
import sys
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.db.repository import _attach_cached_table_bboxes  # noqa: E402
from src.indexing.chunker import BGEChunker  # noqa: E402

cfg = get_settings()
ch = BGEChunker(cfg)
out = {}
with get_connection(cfg) as conn:
    for src in conn.execute("SELECT source_id, thread_id, attachment_filename FROM sources ORDER BY attachment_filename").fetchall():
        sid = UUID(str(src["source_id"]))
        units = conn.execute(
            """SELECT eu.unit_id, eu.physical_page_num, eu.unit_type, eu.heading_path, eu.content_text, eu.bbox_json,
                      eu.extraction_run_id, eu.extractor
               FROM extracted_units eu LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
               WHERE eu.source_id = %s AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
               ORDER BY eu.physical_page_num, eu.unit_id""", (str(sid),)).fetchall()
        if not units:
            continue
        tables = conn.execute(
            """SELECT st.table_id, st.physical_page_num, st.table_title, st.flattened_headers, st.rows_json,
                      st.markdown_text, st.detected_unit, st.bbox_json, st.extraction_run_id, st.logical_table_id,
                      ts.segment_order, ts.inherited_heading_path
               FROM structured_tables st LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
               LEFT JOIN table_segments ts ON ts.table_id = st.table_id
               WHERE st.source_id = %s AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
               ORDER BY st.physical_page_num, st.table_id""", (str(sid),)).fetchall()
        tables = _attach_cached_table_bboxes(cfg.extraction_cache_dir, tables)
        tid = UUID(str(src["thread_id"])) if src["thread_id"] else None
        name = str(src["attachment_filename"])
        chunks = ch.chunk_extracted_units(units, thread_id=tid, source_id=sid, attachment_filename=name)
        chunks += ch.chunk_structured_tables(tables, thread_id=tid, source_id=sid, attachment_filename=name, units=units)
        for c in chunks:
            key = f"{name}#{c.physical_page_num}"
            out.setdefault(key, []).append(
                {"type": c.chunk_type, "heading": (c.metadata_json or {}).get("heading_path"), "text": c.content_text}
            )
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(len(out), "pages", sum(len(v) for v in out.values()), "chunks")
