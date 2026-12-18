"""Cross-page check for Financial.pdf pages 200-201 (Pool Re credit risk): does retrieval bring back both pages
(directly or through the stitched logical table), and does the answer use both?

usage: python gpu_run/cross_page_check.py [out.json]   (needs the 8006 server running for the answer step)
"""
import json
import re
import sys
from uuid import UUID

import httpx

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.qa.verifier import QAPipeline  # noqa: E402

THREAD = UUID("a44febf3-86f5-425a-9f00-a69e0d5b5b3d")
SPLIT_TABLE = "d16af640-150a-4341-b518-48e4b340c44f"  # assets bearing credit risk: rows on p200 + p201
CASES = [
    ("A", "What was the total exposure of Pool Re's investment fund to credit risk at 31 March 2025, and which asset categories make up that total?",
     ["6,583", "633", "5,469", "98", "305", "42", "36"]),
    ("B", "Break down Pool Re's assets bearing credit risk by credit rating at 31 March 2025, and what share was invested in UK government gilts and other AAA/AA assets?",
     ["940", "1,314", "2,079", "35%"]),
    ("C", "What was Pool Re's maximum credit risk exposure to a single counterparty at the reporting date, excluding gilts and US Government Securities?",
     ["1.38%"]),
    ("D", "List every line of Pool Re's assets bearing credit risk at 31 March 2025 and show that they add up to the total.",
     ["633", "5,469", "98", "305", "42", "36", "6,583"]),
]
cfg = get_settings()
qa = QAPipeline(cfg)
out = []
with get_connection(cfg) as conn:
    # re-reads give new table ids: find the stitched table by its p201 total row
    SPLIT_TABLE = str(conn.execute("""SELECT st.logical_table_id FROM structured_tables st JOIN extraction_runs er ON er.run_id = st.extraction_run_id
        WHERE er.is_current AND st.physical_page_num = 201 AND st.markdown_text LIKE '%%Other debtors%%' AND st.col_count = 3""").fetchone()["logical_table_id"])
    res = qa.thread_resolver.resolve_thread(conn, thread_id=THREAD, source_id=None)
    for key, q, facts in CASES:
        r = qa.retriever.retrieve(conn, q, thread_id=THREAD, active_constraints=res.active_constraints)
        pages = [ch.physical_page_num for ch in r.chunks]
        text = " ".join([ch.content_text for ch in r.chunks] + [t.markdown_text for t in r.parent_tables])
        seen_facts = [f for f in facts if f in text]
        split_rows = {ch.physical_page_num for ch in r.chunks if str(ch.metadata_json.get("logical_table_id")) == SPLIT_TABLE}
        expanded = {t.physical_page_num for t in r.parent_tables if str(t.logical_table_id) == SPLIT_TABLE} == {200, 201}
        print(f"{key}: top8 pages={pages} | split-table chunks from pages {sorted(split_rows)} | whole table via expansion={expanded} "
              f"| facts in evidence {len(seen_facts)}/{len(facts)} missing={[f for f in facts if f not in seen_facts]}", flush=True)
        ans = httpx.post("http://127.0.0.1:8006/api/ask", json={"thread_id": str(THREAD), "question_text": q}, timeout=300).json()
        a = ans.get("answer", ans)
        atext = a.get("answer_text", "")
        print(f"   answer [{a.get('status')}]: {atext[:400]!r}")
        print(f"   facts in answer: {[f for f in facts if f in atext]}", flush=True)
        out.append({"case": key, "question": q, "pages": pages, "facts_in_evidence": seen_facts, "split_table_pages": sorted(split_rows),
                    "expanded": expanded, "status": a.get("status"), "answer": atext})
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
