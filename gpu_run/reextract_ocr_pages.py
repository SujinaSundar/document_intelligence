"""Re-extract the pages whose current text came from RapidOCR (docling_fast / docling_table / strip_ocr), then
re-chunk and re-embed each source. Used after the OCR resolution fix (docling-*-v4): old runs stay in
extraction_runs (is_current=FALSE) and can be restored with rollback_page_extraction_run.

usage: python gpu_run/reextract_ocr_pages.py [--dry-run]
"""
import sys
import time
from pathlib import Path
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.db.repository import index_source  # noqa: E402
from src.extraction.router import ExtractionRouter  # noqa: E402

OCR_EXTRACTORS = ("docling_fast", "docling_table", "strip_ocr")
dry = "--dry-run" in sys.argv
cfg = get_settings()
print("db", cfg.database_url.rsplit("/", 1)[-1], "gpu_ocr", bool(cfg.gpu_infer_cmd), "dry_run", dry, flush=True)

with get_connection(cfg) as conn:
    rows = conn.execute(
        """SELECT u.source_id, s.raw_bytes_path, s.attachment_filename,
                  array_agg(DISTINCT u.physical_page_num ORDER BY u.physical_page_num) AS pages
           FROM extracted_units u JOIN sources s USING (source_id)
           LEFT JOIN extraction_runs er ON er.run_id = u.extraction_run_id
           WHERE (u.extraction_run_id IS NULL OR er.is_current) AND u.extractor = ANY(%s)
           GROUP BY 1, 2, 3""",
        (list(OCR_EXTRACTORS),),
    ).fetchall()
    for r in rows:
        sid, pages = UUID(str(r["source_id"])), set(r["pages"])
        print(f"{r['attachment_filename']}: {len(pages)} pages {sorted(pages)}", flush=True)
        if dry:
            continue
        pdf = Path(r["raw_bytes_path"]).read_bytes()
        n_pages = conn.execute("SELECT count(*) AS n FROM page_manifest WHERE source_id=%s", (str(sid),)).fetchone()["n"]
        t = time.perf_counter()
        router = ExtractionRouter(cfg)
        res = router.extract_pdf_bytes(
            pdf, source_id=sid, conn=conn, skip_pages=set(range(1, n_pages + 1)) - pages,
            on_page_complete=lambda rp: print(f"   page {rp.physical_page_num}: {rp.selected_tool} {rp.status}", flush=True),
        )
        conn.commit()
        chunks = index_source(conn, sid, settings=cfg)
        conn.commit()
        print(f"   re-extracted {len(res.pages)} pages, {len(chunks)} chunks, {time.perf_counter() - t:.0f}s", flush=True)
