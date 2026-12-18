"""Re-run the normal extraction path (primary extractor -> completeness check -> escalation only when a check
fails) on chosen pages of an already-ingested PDF, saving results the same way ingest does. Unlike
`src.cli retry-needs-review`, which always goes straight to the vision model.

usage: python gpu_run/rerun_pages.py <source_id> <page,page,...> [--fresh-vision]
  --fresh-vision: ignore cached vision-model results for these pages (a new call replaces the cache entry)
"""
import json
import sys
from pathlib import Path
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.extraction.page_profiler import PageProfile  # noqa: E402
from src.extraction.router import ExtractionRouter  # noqa: E402
from src.intake.malware_scanner import ScanReceipt  # noqa: E402
from src.telemetry import TelemetryLogger  # noqa: E402

sid = UUID(sys.argv[1])
targets = {int(p) for p in sys.argv[2].split(",")}
cfg = get_settings()
with get_connection(cfg) as conn:
    src = conn.execute("SELECT raw_bytes_path FROM sources WHERE source_id = %s", (str(sid),)).fetchone()
    rr = conn.execute(
        "SELECT receipt_id, engine_version, verdict, signature, quarantine_path, scanned_at FROM scan_receipts "
        "WHERE source_id = %s ORDER BY scanned_at DESC LIMIT 1", (str(sid),)).fetchone()
    if rr is None or rr["verdict"] != "CLEAN":
        sys.exit("no CLEAN scan receipt: refusing to open the PDF")
    receipt = ScanReceipt(source_id=sid, **{k: rr[k] for k in rr.keys()})
    profiles = []
    for mr in conn.execute(
        """SELECT physical_page_num, page_type, native_text_chars, vector_drawing_count, embedded_image_area_ratio,
                  text_column_count, orientation_angle, mixed_native_image, has_table_signals, canonical_objects_json,
                  status
           FROM page_manifest WHERE source_id = %s ORDER BY physical_page_num""", (str(sid),)).fetchall():
        d = dict(mr)
        canon = d.pop("canonical_objects_json", None) or []
        d["canonical_objects"] = json.loads(canon) if isinstance(canon, str) else canon
        profiles.append(PageProfile.model_validate(d))
    skip = {p.physical_page_num for p in profiles} - targets
    router = ExtractionRouter(settings=cfg, telemetry=TelemetryLogger(conn))
    if "--fresh-vision" in sys.argv[3:]:
        cache_get = router.cache.get
        router.cache.get = lambda h, name, fp, pnum: None if name == "vision_llm" else cache_get(h, name, fp, pnum)

    def done(r) -> None:
        print(r.physical_page_num, r.status, r.selected_tool, r.completeness.reasons if r.completeness else "",
              (r.extraction.raw_metadata or {}).get("ocr_misreads_fixed", 0) if r.extraction else "", flush=True)
        conn.commit()

    router.extract_pdf_bytes(Path(src["raw_bytes_path"]).read_bytes(), scan_receipt=receipt, source_id=sid, conn=conn,
                             profiles=profiles, skip_pages=skip, on_page_complete=done)
    conn.commit()
