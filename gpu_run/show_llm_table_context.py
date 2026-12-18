"""Rebuild the QA prompt for a question (no answer call) and print the parent-table entries the LLM receives.
Usage: python gpu_run/show_llm_table_context.py <thread_id> "<question>" [text-filter]"""
import json, sys
from uuid import UUID
from src.config import get_settings
from src.db.connection import get_connection
from src.db.repository import get_thread_sources
from src.telemetry import TelemetryLogger
from src.qa.retriever import HybridRetriever
from src.qa.verifier import QAPipeline

tid, question = UUID(sys.argv[1]), sys.argv[2]
flt = sys.argv[3] if len(sys.argv) > 3 else ""
cfg = get_settings()
with get_connection(cfg) as conn:
    sid = next(UUID(str(s["source_id"])) for s in get_thread_sources(conn, tid) if s["status"] != "quarantined")
    tel = TelemetryLogger(conn=conn)
    qa = QAPipeline(settings=cfg, telemetry=tel, retriever=HybridRetriever(settings=cfg, telemetry=tel, use_reranker=True))
    res = qa.thread_resolver.resolve_thread(conn, thread_id=tid, source_id=sid)
    retrieval = qa.retrieve_for_question(conn, question, thread_id=tid, source_id=sid, resolution=res)
    budget = cfg.gemini_qa_prompt_max_tokens if (not cfg.local_only and cfg.gemini_api_key.strip()) else max(2000, cfg.ollama_num_ctx - cfg.ollama_num_predict)  # same rule as QAPipeline._try_ai_synthesize
    prompt = qa._build_bounded_prompt(question, retrieval, res, max_prompt_tokens=budget)
    conn.rollback()
ctx = prompt[prompt.index("{", prompt.index("CONTEXT:")):prompt.rindex("}") + 1]
payload = json.loads(ctx)
for t in payload["parent_tables"]:
    if flt in t["markdown_text"]:
        print(json.dumps({k: v for k, v in t.items() if k != "markdown_text"}, ensure_ascii=False))
        print(t["markdown_text"], "\n")
if not payload["parent_tables"]:
    print("No parent tables in the prompt (all dropped by the token budget).")
