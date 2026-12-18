"""Check production retrieval (thread resolver constraints + HybridRetriever top_k=8 with reranker) for the
finance-review email questions against evidence pages located in the PDF text.

usage: python gpu_run/retrieval_check.py [out.json]
"""
import email
import json
import re
import sys
from email import policy
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.qa.verifier import QAPipeline  # noqa: E402

THREAD = UUID("a44febf3-86f5-425a-9f00-a69e0d5b5b3d")
# evidence location per question: "email" or physical PDF pages (all needed pages listed)
KEY = {"Q1": ["email"], "Q2": [7], "Q3": [143], "Q4": [144], "Q5": [49, 144], "Q6": [109],
       "Q7": [126, 128], "Q8": [254], "Q9": ["email"]}

m = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"), policy=policy.default)
body = m.get_body(preferencelist=("plain",)).get_content()
questions = {q: t.strip() for q, t in re.findall(r"^(Q\d)\.?\s*(.+)$", body, re.M)}

cfg = get_settings()
qa = QAPipeline(cfg)
report = []
with get_connection(cfg) as conn:
    res = qa.thread_resolver.resolve_thread(conn, thread_id=THREAD, source_id=None)
    for q, text in questions.items():
        r = qa.retrieve_for_question(conn, text, thread_id=THREAD, source_id=None, resolution=res)
        got = ["email" if ch.chunk_type == "email_message" else ch.physical_page_num for ch in r.chunks]
        need = KEY[q]
        ranks = {str(n): (got.index(n) + 1 if n in got else None) for n in need}
        ok = all(v is not None for v in ranks.values())
        report.append({"q": q, "need": need, "ranks": ranks, "all_found": ok, "retrieved": got,
                       "types": [ch.chunk_type for ch in r.chunks], "reranker": r.used_reranker})
        print(f"{q}: {'OK  ' if ok else 'MISS'} need={need} rank={ranks} top8={got}", flush=True)
if len(sys.argv) > 1:
    json.dump(report, open(sys.argv[1], "w"), indent=1)
