"""Dry run of the OCR gap-fill on every stored vision page: lists the OCR lines it would add. Saves nothing and
makes no model call (OCR comes from docling's cache, or runs locally when not cached).

usage: python gpu_run/gapfill_dryrun.py <source_id> [page,page,...]
"""
import sys
from pathlib import Path
from uuid import UUID

import pymupdf

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.extraction.extractors.base import BBox, ExtractedTable, ExtractedUnit, PageExtractionResult  # noqa: E402
from src.extraction.extractors.docling_ext import MODE_FAST, MODE_TABLE  # noqa: E402
from src.extraction.router import ExtractionRouter, auto_deskew_png, fill_vision_gaps_from_ocr  # noqa: E402

sid = UUID(sys.argv[1])
only = {int(p) for p in sys.argv[2].split(",")} if len(sys.argv) > 2 else None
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
    total = 0
    for pg in pages:
        p = int(pg["p"])
        if only and p not in only:
            continue
        units = [ExtractedUnit(unit_type=r["unit_type"], content_text=r["content_text"], confidence=r["confidence"] or 1.0,
                               extractor=r["extractor"], bbox_json=BBox(**r["bbox_json"]) if r["bbox_json"] else None)
                 for r in conn.execute("SELECT unit_type, content_text, confidence, extractor, bbox_json FROM extracted_units "
                                       "WHERE extraction_run_id=%s AND extractor='vision_llm'", (str(pg["run_id"]),))]
        tables = [ExtractedTable(table_title=r["table_title"], flattened_headers=r["flattened_headers"], rows_json=r["rows_json"],
                                 row_count=len(r["rows_json"]), col_count=len(r["flattened_headers"]), extractor="vision_llm",
                                 bbox_json=BBox(**r["bbox_json"]) if r["bbox_json"] else None)
                  for r in conn.execute("SELECT table_title, flattened_headers, rows_json, bbox_json FROM structured_tables "
                                        "WHERE extraction_run_id=%s", (str(pg["run_id"]),))]
        vlm = PageExtractionResult(physical_page_num=p, extractor="vision_llm", extractor_version="stored", units=units, tables=tables)
        raw = doc.load_page(p - 1).get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
        png, w, h, _ = auto_deskew_png(raw, hint_orientation=int(pg["o"] or 0))
        base = str(pg["t"]).split("->")[0]
        ocr = router._extract_docling_cached(png_bytes=png, png_hash=router.cache.png_input_hash(png), physical_page_num=p,
                                             source_id=sid, mode=MODE_FAST if "docling_fast" in base else MODE_TABLE)
        filled = fill_vision_gaps_from_ocr(vlm, ocr, w, h)
        added = filled.units[len(vlm.units):]
        total += len(added)
        if added:
            print(f"p{p} +{len(added)}: " + " || ".join(u.content_text.replace("\n", " ")[:90] for u in added[:6]), flush=True)
    print(f"vision pages: {len(pages)}; OCR lines that would be added: {total}")
