"""Compare numbers in Ollama dense-page output (ollama_dense_pages.py JSON) with the Gemini-run DB (email_intel):
per page, per stored extractor (OCR / Gemini vision), number recall and precision.

usage: python gpu_run/ollama_dense_compare.py <dense_pages.json>
"""
import json, re, sys
import psycopg


def nums(text: str) -> set[str]:  # same normalisation as ollama_dense_pages.py
    out = set()
    for m in re.findall(r"\(?-?\d[\d,]*\.?\d*\)?", text):
        n = re.sub(r"[(),]", "", m).rstrip(".")
        if sum(c.isdigit() for c in n) >= 3:
            out.add(n)
    return out

SOURCE = "87bfbf60-356d-47b7-a8f3-f8d9c0589129"  # Financial.pdf in the booking-2 Gemini run
rows = json.load(open(sys.argv[1]))
with psycopg.connect("postgresql://postgres:postgres@localhost:55432/email_intel") as con:
    for r in rows:
        if not r.get("ok"):
            print(f"page {r['page']}: Ollama FAILED: {r.get('error', '')[:200]}")
            continue
        got = nums(r["text"])
        by_ext: dict[str, str] = {}
        for ext, txt, sj in con.execute(
            "SELECT extractor, content_text, structured_json::text FROM extracted_units WHERE source_id=%s AND physical_page_num=%s",
            (SOURCE, r["page"])):
            by_ext[ext] = by_ext.get(ext, "") + " " + txt + " " + (sj or "")
        for (sj,) in con.execute(
            "SELECT row_to_json(t)::text FROM structured_tables t WHERE source_id=%s AND physical_page_num=%s", (SOURCE, r["page"])):
            by_ext["tables"] = by_ext.get("tables", "") + " " + sj
        print(f"page {r['page']}: ollama {r['secs']}s extractor={r['extractor']} split={r.get('split_rows')} numbers={len(got)}")
        for ext, txt in sorted(by_ext.items()):
            ref = nums(txt)
            both = ref & got
            print(f"   vs {ext:28s} ref={len(ref):4d} match={len(both):4d} recall={len(both)/max(len(ref),1):.2f} "
                  f"precision={len(both)/max(len(got),1):.2f} | ollama-only sample={sorted(got-ref)[:6]} ref-only sample={sorted(ref-got)[:6]}")
