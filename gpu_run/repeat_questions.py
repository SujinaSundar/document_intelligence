"""Ask the same questions N times through the full QA pipeline (no persistence) and record status, values,
planned searches and failure reasons per run. usage: python gpu_run/repeat_questions.py <n> out.json"""
import json
import re
import sys
from collections import Counter
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.qa.verifier import QAPipeline  # noqa: E402

T = UUID("a44febf3-86f5-425a-9f00-a69e0d5b5b3d")
import email  # noqa: E402
from email import policy  # noqa: E402

_body = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"),
                                       policy=policy.default).get_body(preferencelist=("plain",)).get_content()
_all = {q: t.strip() for q, t in re.findall(r"^(Q\d)\.?\s*(.+)$", _body, re.M)}
QS = {k: _all[k] for k in ("Q5", "Q7")}
n, out = int(sys.argv[1]), sys.argv[2]
cfg = get_settings()
qa = QAPipeline(cfg)
plans: dict = {}
orig_plan = qa._plan_searches


def spy(q, **kw):
    plans[q] = orig_plan(q, **kw)
    return plans[q]


qa._plan_searches = spy
runs = []
with get_connection(cfg) as conn:
    res = qa.thread_resolver.resolve_thread(conn, thread_id=T, source_id=None)
    for i in range(n):
        for k, q in QS.items():
            v = qa.answer_question(conn, q, thread_id=T, resolution=res, persist=False)
            vals = [rv.raw_text for rv in v.reported_values]
            correct = k != "Q5" or {"28,873", "30,169"} <= {re.sub(r"[£m\s]", "", x) for x in vals}
            runs.append({"run": i + 1, "q": k, "status": v.status, "correct_q5_values": correct, "values": vals,
                         "plan": plans.get(q), "failures": v.verifier_checks.failure_reasons, "answer": v.answer_text})
            print(i + 1, k, v.status, "| values", vals[:4], "| plan", plans.get(q), flush=True)
json.dump(runs, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k in QS:
    c = Counter(r["status"] for r in runs if r["q"] == k)
    print(k, dict(c), "| Q5 exact values found:" if k == "Q5" else "",
          sum(r["correct_q5_values"] for r in runs if r["q"] == k) if k == "Q5" else "")
