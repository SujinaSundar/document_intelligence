"""Body reading-order changes (headers/footers excluded) between the pre-change ordering and the current
src.indexing.chunker._reading_order, for one PDF source. usage: python gpu_run/order_diff.py <source_id>"""
import sys
sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.indexing import chunker as C  # noqa: E402


def old_order(units):
    boxed = [(b, u) for u in units if (b := C._norm_bbox_coords(u.get("bbox_json"))) is not None]
    if len(boxed) < len(units):
        return units
    boxed.sort(key=lambda bu: (bu[0][1], bu[0][0])); ordered, band = [], []
    def flush():
        cols = []
        for b, u in band:
            col = next((c for c in cols if b[0] < c[1] and b[2] > c[0]), None)
            if col is None: cols.append([b[0], b[2], [u]])
            else: col[0], col[1] = min(col[0], b[0]), max(col[1], b[2]); col[2].append(u)
        for col in sorted(cols, key=lambda c: c[0]): ordered.extend(col[2])
        band.clear()
    for b, u in boxed:
        if b[2] - b[0] > 0.55: flush(); ordered.append(u)
        else: band.append((b, u))
    flush(); return ordered


with get_connection(get_settings()) as conn:
    rows = conn.execute("""SELECT eu.unit_id, eu.physical_page_num, eu.unit_type, eu.content_text, eu.bbox_json
        FROM extracted_units eu JOIN extraction_runs er ON er.run_id = eu.extraction_run_id AND er.is_current
        WHERE eu.source_id = %s ORDER BY eu.physical_page_num, eu.unit_id""", (sys.argv[1],)).fetchall()
pages = {}
for r in rows:
    pages.setdefault(r["physical_page_num"], []).append(dict(r))
changed = []
for p, us in sorted(pages.items()):
    o = [u["unit_id"] for u in old_order(us) if not C._is_page_furniture(u)]
    new = [u for u in C._reading_order(us) if not C._is_page_furniture(u)]
    n = [u["unit_id"] for u in new]
    if o != n:
        moved = [u for u in new if o.index(u["unit_id"]) != n.index(u["unit_id"])]
        changed.append(p)
        print(p, f"moved {len(moved)}/{len(n)} |", " / ".join(u["content_text"][:40].replace("\n", " ") for u in moved[:3]))
print("pages with body reading order changed:", len(changed), changed)
