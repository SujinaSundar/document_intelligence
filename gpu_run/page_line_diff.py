"""Line-level diff of one page's prose chunks (with section labels) between two chunk_snapshot.py outputs.
usage: python gpu_run/page_line_diff.py before.json after.json <page> [type]"""
import difflib, json, re, sys
a = json.load(open(sys.argv[1], encoding="utf-8")); b = json.load(open(sys.argv[2], encoding="utf-8"))
k = next(x for x in a if x.startswith("Financial") and int(x.split("#")[1]) == int(sys.argv[3]))
typ = sys.argv[4] if len(sys.argv) > 4 else "prose"
def lines(d):
    out = []
    for c in d[k]:
        if c["type"] != typ: continue
        out.append(f"=== [{c['heading']}]")
        out += [l for l in re.sub(r"^\[Section: .*?\]\n", "", c["text"]).split("\n") if l.strip()]
    return out
for l in difflib.unified_diff(lines(a), lines(b), lineterm="", n=1):
    if not l.startswith(("---", "+++")): print(l[:150])
