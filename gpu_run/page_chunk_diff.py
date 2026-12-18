"""Print one page's chunks before/after from two chunk_snapshot.py outputs.
usage: python gpu_run/page_chunk_diff.py before.json after.json <page> [type]"""
import json, re, sys
a = json.load(open(sys.argv[1], encoding="utf-8")); b = json.load(open(sys.argv[2], encoding="utf-8"))
k = next(x for x in a if x.startswith("Financial") and int(x.split("#")[1]) == int(sys.argv[3]))
typ = sys.argv[4] if len(sys.argv) > 4 else "prose"
for n, d in (("BEFORE", a), ("AFTER", b)):
    print(f"--- {n} p{sys.argv[3]}")
    for c in d[k]:
        if c["type"] == typ:
            body = re.sub(r"^\[Section: .*?\]\n", "", c["text"]).replace("\n\n", " / ")
            print(f"  [{c['heading']}] {body[:230]}")
