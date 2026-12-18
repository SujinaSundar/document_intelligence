"""Q5 with the old vs new answer prompt, alternating; records status, values and each answer-call time."""
import re, sys, time
from uuid import UUID
sys.path.insert(0, ".")
import email
from email import policy
import src.qa.verifier as V
from src.config import get_settings
from src.db.connection import get_connection

NEW = V._QA_PROMPT
start = NEW.index("Each reported_values item")
OLD = NEW[:start] + NEW[NEW.index("Output strict JSON"):]
assert "reported_values item" not in OLD and len(OLD) < len(NEW)
body = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"),
                                      policy=policy.default).get_body(preferencelist=("plain",)).get_content()
Q5 = dict(re.findall(r"^(Q\d)\.?\s*(.+)$", body, re.M))["Q5"].strip()
T = UUID("a44febf3-86f5-425a-9f00-a69e0d5b5b3d")
cfg = get_settings(); qa = V.QAPipeline(cfg)
calls = []
orig = qa._call_gemini if hasattr(qa, "_call_gemini") else None
synth = None
for obj in (qa, getattr(qa, "synthesizer", None)):
    if obj is not None and hasattr(obj, "_call_gemini"):
        synth = obj
o = synth._call_gemini
def timed(prompt_text, *, model):
    t = time.time()
    try:
        r = o(prompt_text, model=model); calls.append(f"{time.time()-t:.1f}s ok"); return r
    except Exception as e:
        calls.append(f"{time.time()-t:.1f}s {type(e).__name__}"); raise
synth._call_gemini = timed
with get_connection(cfg) as conn:
    res = qa.thread_resolver.resolve_thread(conn, thread_id=T, source_id=None)
    for i, (name, p) in enumerate([("old", OLD), ("new", NEW), ("old", OLD), ("new", NEW)]):
        V._QA_PROMPT = p; calls.clear(); t = time.time()
        v = qa.answer_question(conn, Q5, thread_id=T, resolution=res, persist=False)
        vals = [rv.raw_text for rv in v.reported_values]
        print(f"run{i//2+1} {name}: {v.status} total {time.time()-t:.0f}s | answer calls {calls} | values {vals}", flush=True)
        print("   ", v.answer_text[:260].replace("\n", " "), flush=True)
