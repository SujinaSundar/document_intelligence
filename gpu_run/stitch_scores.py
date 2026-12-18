"""Score every adjacent-page table pair the stitcher compares, without saving (rolled back).
usage: python gpu_run/stitch_scores.py <source_id> out.txt"""
import sys
from uuid import UUID

sys.path.insert(0, ".")
import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

import src.extraction.table_stitcher as ts  # noqa: E402

seen = []
orig = ts.assess_table_continuation


def spy(prev, nxt, *a, **k):
    r = orig(prev, nxt, *a, **k)
    seen.append((prev["physical_page_num"], nxt["physical_page_num"], r))
    return r


ts.assess_table_continuation = spy
c = psycopg.connect("postgresql://postgres:postgres@localhost:55432/email_intel", row_factory=dict_row)
try:
    ts.stitch_source_tables(c, UUID(sys.argv[1]))
finally:
    c.rollback()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for p, q, r in seen:
        f.write(f"p{p}->{q} {r.decision} {r.score:.2f} {r.reasons}\n")
print(len(seen), "pairs,", sum(r.decision == "auto_link" for *_, r in seen), "linked")
