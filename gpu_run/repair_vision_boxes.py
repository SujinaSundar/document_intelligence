"""Turn stored vision boxes that were written the other way round, checked per box against the page's OCR read
(align_vision_boxes_to_ocr). Makes no model call: OCR comes from docling's cache, or runs locally when not cached.
Dry run by default; --apply updates bbox_json of the current reads (re-index afterwards to rebuild chunks).

usage: python gpu_run/repair_vision_boxes.py <source_id> [page,page,...] [--apply]
"""
import sys
import time
from pathlib import Path
from uuid import UUID

import pymupdf

sys.path.insert(0, ".")
from psycopg.types.json import Jsonb  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.extraction.extractors.base import BBox, ExtractedTable, ExtractedUnit, PageExtractionResult  # noqa: E402
from src.extraction.extractors.docling_ext import MODE_FAST, MODE_TABLE  # noqa: E402
from src.extraction.router import ExtractionRouter, align_vision_boxes_to_ocr, auto_deskew_png  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
apply = "--apply" in sys.argv
sid = UUID(args[0])
only = {int(p) for p in args[1].split(",")} if len(args) > 1 else None
cfg = get_settings()
router = ExtractionRouter(settings=cfg)
with get_connection(cfg) as conn:
    pdf = Path(conn.execute("SELECT raw_bytes_path FROM sources WHERE source_id=%s", (str(sid),)).fetchone()["raw_bytes_path"])
    pages = conn.execute(
        """SELECT pm.physical_page_num p, pm.orientation_angle o, er.run_id, er.selected_tool t
           FROM page_manifest pm JOIN extraction_runs er ON er.run_id = pm.current_run_id
           WHERE pm.source_id = %s AND er.selected_tool LIKE '%%vision_llm%%' ORDER BY 1""", (str(sid),)).fetchall()
    doc = pymupdf.open(pdf)
    scale = cfg.render_dpi / 72.0
    total_units = total_tables = 0
    for pg in pages:
        p = int(pg["p"])
        if only and p not in only:
            continue
        urows = conn.execute("SELECT unit_id, unit_type, content_text, confidence, extractor, bbox_json FROM extracted_units "
                             "WHERE extraction_run_id=%s AND extractor='vision_llm' ORDER BY unit_id", (str(pg["run_id"]),)).fetchall()
        trows = conn.execute("SELECT table_id, table_title, flattened_headers, rows_json, bbox_json FROM structured_tables "
                             "WHERE extraction_run_id=%s ORDER BY table_id", (str(pg["run_id"]),)).fetchall()
        units = [ExtractedUnit(unit_type=r["unit_type"], content_text=r["content_text"], confidence=r["confidence"] or 1.0,
                               extractor=r["extractor"], bbox_json=BBox(**r["bbox_json"]) if r["bbox_json"] else None)
                 for r in urows]
        tables = [ExtractedTable(table_title=r["table_title"], flattened_headers=r["flattened_headers"], rows_json=r["rows_json"],
                                 row_count=len(r["rows_json"]), col_count=len(r["flattened_headers"]), extractor="vision_llm",
                                 bbox_json=BBox(**r["bbox_json"]) if r["bbox_json"] else None) for r in trows]
        vlm = PageExtractionResult(physical_page_num=p, extractor="vision_llm", extractor_version="stored", units=units, tables=tables)
        t0 = time.time()
        raw = doc.load_page(p - 1).get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
        png, w, h, _ = auto_deskew_png(raw, hint_orientation=int(pg["o"] or 0))
        base = str(pg["t"]).split("->")[0]
        ocr = router._extract_docling_cached(png_bytes=png, png_hash=router.cache.png_input_hash(png), physical_page_num=p,
                                             source_id=sid, mode=MODE_FAST if "docling_fast" in base else MODE_TABLE)
        out = align_vision_boxes_to_ocr(vlm, ocr, w, h)
        secs = time.time() - t0
        changed_u = [(r, n) for r, o, n in zip(urows, units, out.units) if n.bbox_json is not o.bbox_json]
        changed_t = [(r, n) for r, o, n in zip(trows, tables, out.tables) if n.bbox_json is not o.bbox_json]
        total_units += len(changed_u)
        total_tables += len(changed_t)
        if changed_u or changed_t:
            print(f"p{p}: {len(changed_t)} table(s), {len(changed_u)} unit(s) turned of {len(tables)}/{len(units)}"
                  f" | e.g. {[r['content_text'][:40] for r, _ in changed_u[:2]]}", flush=True)
        if secs > 10:
            print(f"   p{p}: OCR not cached, ran locally in {secs:.0f}s", flush=True)
        if apply:
            for r, n in changed_u:
                conn.execute("UPDATE extracted_units SET bbox_json=%s WHERE unit_id=%s",
                             (Jsonb(n.bbox_json.model_dump()), r["unit_id"]))
            for r, n in changed_t:
                conn.execute("UPDATE structured_tables SET bbox_json=%s WHERE table_id=%s",
                             (Jsonb(n.bbox_json.model_dump()), r["table_id"]))
            conn.commit()
    print(f"vision pages: {len(pages)}; boxes turned: {total_tables} tables, {total_units} units"
          f"{' (applied)' if apply else ' (dry run)'}")
