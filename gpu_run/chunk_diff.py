"""Compare two chunk_snapshot.py outputs. usage: python gpu_run/chunk_diff.py before.json after.json"""
import json, re, sys
a = json.load(open(sys.argv[1], encoding="utf-8")); b = json.load(open(sys.argv[2], encoding="utf-8"))
strip = lambda t: re.sub(r"^\[Section: .*?\]\n", "", t)
pg = lambda k: int(k.split("#")[1]) if k.startswith("Financial") else k
def words(cs): return re.findall(r"\w+", " ".join(strip(c["text"]) for c in cs))
res = {"labels only": [], "regrouped, same order": [], "reading order changed": []}
for k in a:
    pa = [c for c in a[k] if c["type"] == "prose"]; pb = [c for c in b.get(k, []) if c["type"] == "prose"]
    if [(c["heading"], c["text"]) for c in pa] == [(c["heading"], c["text"]) for c in pb]: continue
    if [strip(c["text"]) for c in pa] == [strip(c["text"]) for c in pb]: res["labels only"].append(pg(k))
    elif words(pa) == words(pb): res["regrouped, same order"].append(pg(k))
    else: res["reading order changed"].append(pg(k))
tbl = [pg(k) for k in a if [(c["heading"], c["text"]) for c in a[k] if c["type"] == "table_row_group"]
       != [(c["heading"], c["text"]) for c in b.get(k, []) if c["type"] == "table_row_group"]]
fig = [pg(k) for k in a if [c["text"] for c in a[k] if c["type"] == "figure"] != [c["text"] for c in b.get(k, []) if c["type"] == "figure"]]
for n, v in res.items(): print(f"prose, {n}: {len(v)} {v}")
print("table headings changed:", len(tbl), tbl); print("figures changed:", len(fig), fig)
for n, d in (("before", a), ("after", b)):
    print(n, "chunks", sum(map(len, d.values())), "| prose chunks without section",
          sum(1 for v in d.values() for c in v if c["type"] == "prose" and not c["heading"]))
