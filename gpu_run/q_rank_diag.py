"""Where does each chunk of a target page rank in every retrieval signal and in the reranker for a question?

usage: python gpu_run/q_rank_diag.py <page> "<question>" [pool_k]
"""
import sys
from uuid import UUID

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.db.connection import get_connection  # noqa: E402
from src.qa.verifier import QAPipeline  # noqa: E402

THREAD = UUID("a44febf3-86f5-425a-9f00-a69e0d5b5b3d")
page, query = int(sys.argv[1]), sys.argv[2]
pool = int(sys.argv[3]) if len(sys.argv) > 3 else 20
cfg = get_settings()
r = QAPipeline(cfg).retriever
with get_connection(cfg) as conn:
    scope, params = r._build_scope_clause(thread_id=THREAD, source_id=None)
    target = conn.execute("SELECT chunk_id, chunk_type, content_text FROM chunks WHERE physical_page_num=%s AND source_id="
                          "'87bfbf60-356d-47b7-a8f3-f8d9c0589129' ORDER BY chunk_type", (page,)).fetchall()
    sigs = {n: [str(x["chunk_id"]) for x in f(conn, query, scope, params, limit=pool)] for n, f in (
        ("dense", r._dense_search), ("tsvector", r._tsvector_search), ("trgm", r._trgm_search),
        ("exact", r._exact_lookup_search))}
    print(f"signals (top {pool}): " + ", ".join(f"{n}={len(v)}" for n, v in sigs.items()))
    for t in target:
        cid = str(t["chunk_id"])
        ranks = {n: (v.index(cid) + 1 if cid in v else None) for n, v in sigs.items()}
        print(f"p{page} {t['chunk_type']:16} {ranks} | {t['content_text'][:90]!r}")
    # reranker over all target chunks + the top dense hits, to see where the target would land if it got there
    pool_rows = {str(x["chunk_id"]): x for x in r._dense_search(conn, query, scope, params, limit=40)}
    for t in target:
        pool_rows[str(t["chunk_id"])] = t
    cids = list(pool_rows)
    sc = r._rerank_candidates(query, [str(pool_rows[c]["content_text"]) for c in cids], cids, source_id=None, conn=conn)
    order = sorted(cids, key=lambda c: sc[c], reverse=True)
    tids = {str(t["chunk_id"]) for t in target}
    print("reranker rank among", len(cids), ":", [(order.index(c) + 1, round(sc[c], 2)) for c in cids if c in tids])
