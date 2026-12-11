"""Step 4: Hybrid dense + tsvector + pg_trgm + exact lookup retriever with RRF, BGE reranker, and table/footnote expansion."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any
from uuid import UUID

import psycopg
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.indexing.embedder import BGEEmbedder, _format_pgvector
from src.qa.thread_resolver import ActiveConstraint
from src.telemetry import StageTimer, TelemetryLogger

_ID_RE = re.compile(r"\b[A-Z]{1,6}[-_]\d[\w-]*\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_MONEY_NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}")

_STOPWORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "are", "was", "were", "been", "have", "has", "had", "does", "did", "will",
    "would", "could", "should", "into", "onto", "about", "total", "please",
    "calculate", "verify", "tell", "give", "find", "show", "much", "many",
}


class ParentTableContext(BaseModel):
    """Full atomic table expanded from structured_tables via parent_table_id."""

    table_id: UUID
    source_id: UUID
    physical_page_num: int
    table_title: str | None = None
    flattened_headers: list[str] = Field(default_factory=list)
    rows_json: list[list[str]] = Field(default_factory=list)
    markdown_text: str = ""
    detected_unit: str | None = None
    integrity_status: str = "valid"


class FootnoteContext(BaseModel):
    """Linked footnote unit from the same page or footnote_unit_ids."""

    unit_id: UUID
    source_id: UUID
    physical_page_num: int
    content_text: str


class RetrievedChunk(BaseModel):
    """Single ranked evidence chunk with RRF, rerank, and expanded table/footnote context."""

    chunk_id: UUID
    thread_id: UUID | None = None
    source_id: UUID | None = None
    physical_page_num: int | None = None
    chunk_type: str
    parent_table_id: UUID | None = None
    content_text: str
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    attachment_filename: str | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    matched_signals: list[str] = Field(default_factory=list)
    parent_table: ParentTableContext | None = None
    linked_footnotes: list[FootnoteContext] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Complete hybrid retrieval output for downstream synthesis/calculation/verification."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    parent_tables: list[ParentTableContext] = Field(default_factory=list)
    footnotes: list[FootnoteContext] = Field(default_factory=list)
    excluded_attachments: list[str] = Field(default_factory=list)
    used_reranker: bool = False
    latency_ms: int = 0


class RetrievalMetrics(BaseModel):
    """Aggregate top-k IR metrics and latency for retrieval evaluation."""

    k: int
    query_count: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    mean_latency_ms: float


class RerankerAblationReport(BaseModel):
    """Comparison of HybridRetriever with vs. without BAAI/bge-reranker-base."""

    with_reranker: RetrievalMetrics
    without_reranker: RetrievalMetrics
    delta_precision: float
    delta_recall: float
    delta_mrr: float
    delta_latency_ms: float


@lru_cache(maxsize=2)
def _get_reranker(model_name: str) -> TextCrossEncoder:
    return TextCrossEncoder(model_name=model_name)


def extract_exact_lookup_tokens(query: str) -> list[str]:
    """Extract exact identifiers, financial literals, and contact strings from a query."""
    tokens: list[str] = []
    for pattern in (_ID_RE, _EMAIL_RE, _PHONE_RE, _MONEY_NUM_RE):
        for m in pattern.finditer(query):
            val = m.group(0).strip()
            if val and val not in tokens:
                tokens.append(val)
                stripped = val.replace(",", "").lstrip("$€£")
                if stripped and stripped != val and stripped not in tokens:
                    tokens.append(stripped)
    return tokens


def _build_or_tsquery(query: str) -> str:
    words = [
        w.lower()
        for w in _WORD_RE.findall(query)
        if w.lower() not in _STOPWORDS and len(w) >= 2
    ]
    unique = list(dict.fromkeys(words))[:12]
    if not unique:
        return ""
    # Escape characters meaningful in tsquery
    safe = [re.sub(r"[&|!():*'\s]+", "", w) for w in unique]
    safe = [w for w in safe if w]
    return " | ".join(safe)


def _extract_excluded_filters(
    constraints: list[ActiveConstraint] | None,
) -> tuple[set[str], set[str]]:
    """Return (excluded_attachment_filenames, excluded_phrases) from active constraints."""
    excluded_pdfs: set[str] = set()
    excluded_phrases: set[str] = set()
    if not constraints:
        return excluded_pdfs, excluded_phrases

    for c in constraints:
        for term in c.excluded_terms:
            t_low = term.strip().lower()
            if not t_low:
                continue
            if t_low.endswith(".pdf") or ".pdf" in t_low:
                for m in re.findall(r"[A-Za-z0-9._-]+\.pdf", t_low):
                    excluded_pdfs.add(m)
            else:
                excluded_phrases.add(t_low)
    return excluded_pdfs, excluded_phrases


class HybridRetriever:
    """RRF merger of dense pgvector + tsvector + pg_trgm + exact lookup + BGE reranker + table/footnote expansion."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        embedder: BGEEmbedder | None = None,
        *,
        use_reranker: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self.embedder = embedder or BGEEmbedder(settings=self.settings, telemetry=self.telemetry)
        self.use_reranker = use_reranker

    def retrieve(
        self,
        conn: psycopg.Connection,
        query: str,
        *,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        active_constraints: list[ActiveConstraint] | None = None,
        top_k: int = 8,
        pool_k: int = 20,
        use_reranker: bool = True,
    ) -> RetrievalResult:
        """Execute hybrid retrieval, constraint filtering, optional BGE reranking, and table/footnote expansion."""
        total_timer = StageTimer()
        with total_timer:
            resolved_tid = thread_id
            if resolved_tid is None and source_id is not None:
                row = conn.execute(
                    "SELECT thread_id FROM sources WHERE source_id = %s",
                    (str(source_id),),
                ).fetchone()
                if row and row["thread_id"]:
                    resolved_tid = UUID(str(row["thread_id"]))

            scope_clause, scope_params = self._build_scope_clause(
                thread_id=resolved_tid,
                source_id=source_id,
            )

            # 1. Gather ranked candidate lists from all 4 signals
            dense_rows = self._dense_search(conn, query, scope_clause, scope_params, limit=pool_k)
            tsv_rows = self._tsvector_search(conn, query, scope_clause, scope_params, limit=pool_k)
            trgm_rows = self._trgm_search(conn, query, scope_clause, scope_params, limit=pool_k)
            exact_rows = self._exact_lookup_search(conn, query, scope_clause, scope_params, limit=pool_k)

            # 2. Merge via Reciprocal Rank Fusion (RRF)
            rrf_k = 60.0
            weights = {"dense": 1.0, "tsvector": 1.0, "trgm": 0.85, "exact": 1.35}
            candidates: dict[str, dict[str, Any]] = {}
            scores: dict[str, float] = {}
            signals: dict[str, list[str]] = {}

            for sig_name, rows in (
                ("dense", dense_rows),
                ("tsvector", tsv_rows),
                ("trgm", trgm_rows),
                ("exact", exact_rows),
            ):
                w = weights[sig_name]
                for rank, row in enumerate(rows, start=1):
                    cid = str(row["chunk_id"])
                    candidates.setdefault(cid, row)
                    scores[cid] = scores.get(cid, 0.0) + (w / (rrf_k + rank))
                    sig_list = signals.setdefault(cid, [])
                    if sig_name not in sig_list:
                        sig_list.append(sig_name)

            # 3. Filter out attachment PDFs / chunks explicitly excluded by active_constraints
            excluded_pdfs, excluded_phrases = _extract_excluded_filters(active_constraints)
            filtered_cids: list[str] = []
            for cid, row in candidates.items():
                att_name = str(row.get("attachment_filename") or "").lower()
                meta = row.get("metadata_json") or {}
                if not att_name and isinstance(meta, dict):
                    att_name = str(meta.get("attachment_filename") or "").lower()
                if att_name and att_name in excluded_pdfs:
                    continue
                # Do not exclude email_message chunks that merely discuss the exclusion rule
                if row.get("chunk_type") != "email_message" and excluded_phrases:
                    low_text = str(row.get("content_text") or "").lower()
                    if any(p in low_text for p in excluded_phrases):
                        continue
                filtered_cids.append(cid)

            filtered_cids.sort(key=lambda c: scores[c], reverse=True)
            rerank_cids = filtered_cids[: max(top_k, pool_k)]

            # 4. Local cross-encoder reranking (BAAI/bge-reranker-base)
            rerank_scores: dict[str, float] = {}
            rerank_active = bool(use_reranker and self.use_reranker)
            if rerank_active and rerank_cids:
                rerank_scores = self._rerank_candidates(
                    query,
                    [str(candidates[c]["content_text"]) for c in rerank_cids],
                    rerank_cids,
                    source_id=source_id,
                    conn=conn,
                )

            def _final_rank_key(cid: str) -> float:
                exact_bonus = 0.25 if "exact" in signals.get(cid, ()) else 0.0
                if cid in rerank_scores:
                    # Combine normalized rerank signal + RRF + exact match bonus
                    return rerank_scores[cid] + (scores[cid] * 2.0) + exact_bonus
                return scores[cid] + exact_bonus

            rerank_cids.sort(key=_final_rank_key, reverse=True)
            selected_cids = rerank_cids[:top_k]

            # 5. Expand full parent tables and linked footnotes
            table_map = self._fetch_parent_tables(
                conn,
                [
                    UUID(str(candidates[c]["parent_table_id"]))
                    for c in selected_cids
                    if candidates[c].get("parent_table_id")
                ],
            )
            footnote_map = self._fetch_footnotes_for_chunks(
                conn,
                [candidates[c] for c in selected_cids],
                table_map,
            )

            result_chunks: list[RetrievedChunk] = []
            seen_tables: dict[str, ParentTableContext] = {}
            seen_footnotes: dict[str, FootnoteContext] = {}

            for cid in selected_cids:
                row = candidates[cid]
                meta = row.get("metadata_json") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta)
                att_name = row.get("attachment_filename") or meta.get("attachment_filename")
                ptid = str(row["parent_table_id"]) if row.get("parent_table_id") else None
                parent_tbl = table_map.get(ptid) if ptid else None
                if parent_tbl is not None:
                    seen_tables[str(parent_tbl.table_id)] = parent_tbl

                page_key = (
                    f"{row['source_id']}:{row['physical_page_num']}"
                    if row.get("source_id") and row.get("physical_page_num")
                    else ""
                )
                linked_fns = footnote_map.get(page_key, [])
                for fn in linked_fns:
                    seen_footnotes[str(fn.unit_id)] = fn

                result_chunks.append(
                    RetrievedChunk(
                        chunk_id=UUID(cid),
                        thread_id=UUID(str(row["thread_id"])) if row.get("thread_id") else None,
                        source_id=UUID(str(row["source_id"])) if row.get("source_id") else None,
                        physical_page_num=row.get("physical_page_num"),
                        chunk_type=str(row["chunk_type"]),
                        parent_table_id=UUID(ptid) if ptid else None,
                        content_text=str(row["content_text"]),
                        metadata_json=meta,
                        attachment_filename=att_name,
                        rrf_score=round(scores[cid], 6),
                        rerank_score=round(rerank_scores.get(cid, 0.0), 6),
                        matched_signals=signals.get(cid, []),
                        parent_table=parent_tbl,
                        linked_footnotes=linked_fns,
                    )
                )

        return RetrievalResult(
            query=query,
            chunks=result_chunks,
            parent_tables=list(seen_tables.values()),
            footnotes=list(seen_footnotes.values()),
            excluded_attachments=sorted(excluded_pdfs),
            used_reranker=bool(rerank_scores),
            latency_ms=total_timer.latency_ms,
        )

    @staticmethod
    def _build_scope_clause(
        *,
        thread_id: UUID | None,
        source_id: UUID | None,
    ) -> tuple[str, list[Any]]:
        if thread_id is not None:
            return "c.thread_id = %s", [str(thread_id)]
        if source_id is not None:
            return "c.source_id = %s", [str(source_id)]
        return "TRUE", []

    def _dense_search(
        self,
        conn: psycopg.Connection,
        query: str,
        scope_clause: str,
        scope_params: list[Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        q_vec = _format_pgvector(self.embedder.embed_query(query))
        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename,
                   (1.0 - (c.embedding <=> %s::vector)) AS score
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause} AND c.embedding IS NOT NULL
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (q_vec, *scope_params, q_vec, limit),
        ).fetchall()

    @staticmethod
    def _tsvector_search(
        conn: psycopg.Connection,
        query: str,
        scope_clause: str,
        scope_params: list[Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        or_q = _build_or_tsquery(query)
        if not or_q:
            return []
        return conn.execute(
            f"""
            WITH q AS (
                SELECT COALESCE(
                    NULLIF(websearch_to_tsquery('english', %s), ''::tsquery),
                    to_tsquery('english', %s)
                ) AS tsq,
                to_tsquery('english', %s) AS or_tsq
            )
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename,
                   (ts_rank_cd(c.tsv, q.tsq) * 2.0 + ts_rank_cd(c.tsv, q.or_tsq)) AS score
            FROM chunks c
            CROSS JOIN q
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause} AND c.tsv IS NOT NULL
              AND (c.tsv @@ q.tsq OR c.tsv @@ q.or_tsq)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, or_q, or_q, *scope_params, limit),
        ).fetchall()

    @staticmethod
    def _trgm_search(
        conn: psycopg.Connection,
        query: str,
        scope_clause: str,
        scope_params: list[Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename,
                   GREATEST(similarity(c.content_text, %s), word_similarity(%s, c.content_text)) AS score
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause}
              AND GREATEST(similarity(c.content_text, %s), word_similarity(%s, c.content_text)) > 0.15
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, query, *scope_params, query, query, limit),
        ).fetchall()

    @staticmethod
    def _exact_lookup_search(
        conn: psycopg.Connection,
        query: str,
        scope_clause: str,
        scope_params: list[Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        tokens = extract_exact_lookup_tokens(query)
        if not tokens:
            return []
        like_clauses = " OR ".join(
            "(c.content_text ILIKE %s OR regexp_replace(c.content_text, ',', '', 'g') ILIKE %s)"
            for _ in tokens
        )
        like_params: list[Any] = []
        for tok in tokens:
            pat = f"%{tok}%"
            like_params.extend([pat, pat])

        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause} AND ({like_clauses})
            LIMIT %s
            """,
            (*scope_params, *like_params, limit),
        ).fetchall()

    def _rerank_candidates(
        self,
        query: str,
        docs: list[str],
        cids: list[str],
        *,
        source_id: UUID | None,
        conn: psycopg.Connection,
    ) -> dict[str, float]:
        timer = StageTimer()
        try:
            with timer:
                reranker = _get_reranker(self.settings.reranker_model)
                raw_scores = [float(s) for s in reranker.rerank(query, docs)]
            if self.telemetry is not None:
                self.telemetry.log_call(
                    stage="rerank",
                    provider="local",
                    model=self.settings.reranker_model,
                    source_id=source_id,
                    call_count=len(docs),
                    latency_ms=timer.latency_ms,
                    conn=conn,
                )
            return dict(zip(cids, raw_scores, strict=True))
        except Exception:
            return {}

    @staticmethod
    def _fetch_parent_tables(
        conn: psycopg.Connection,
        table_ids: list[UUID],
    ) -> dict[str, ParentTableContext]:
        if not table_ids:
            return {}
        unique_ids = [str(tid) for tid in dict.fromkeys(table_ids)]
        rows = conn.execute(
            """
            SELECT table_id, source_id, physical_page_num, table_title,
                   flattened_headers, rows_json, markdown_text, detected_unit, integrity_status
            FROM structured_tables
            WHERE table_id = ANY(%s::uuid[])
            """,
            (unique_ids,),
        ).fetchall()
        out: dict[str, ParentTableContext] = {}
        for r in rows:
            headers = r["flattened_headers"]
            if isinstance(headers, str):
                headers = json.loads(headers)
            data_rows = r["rows_json"]
            if isinstance(data_rows, str):
                data_rows = json.loads(data_rows)
            tbl = ParentTableContext(
                table_id=UUID(str(r["table_id"])),
                source_id=UUID(str(r["source_id"])),
                physical_page_num=int(r["physical_page_num"]),
                table_title=r["table_title"],
                flattened_headers=list(headers or []),
                rows_json=[[str(c) for c in row] for row in (data_rows or [])],
                markdown_text=str(r["markdown_text"] or ""),
                detected_unit=r["detected_unit"],
                integrity_status=str(r["integrity_status"] or "valid"),
            )
            out[str(tbl.table_id)] = tbl
        return out

    @staticmethod
    def _fetch_footnotes_for_chunks(
        conn: psycopg.Connection,
        chunk_rows: list[dict[str, Any]],
        table_map: dict[str, ParentTableContext],
    ) -> dict[str, list[FootnoteContext]]:
        pages: set[tuple[str, int]] = set()
        for r in chunk_rows:
            if r.get("source_id") and r.get("physical_page_num"):
                pages.add((str(r["source_id"]), int(r["physical_page_num"])))
        for tbl in table_map.values():
            pages.add((str(tbl.source_id), tbl.physical_page_num))

        if not pages:
            return {}

        source_ids = list({p[0] for p in pages})
        rows = conn.execute(
            """
            SELECT unit_id, source_id, physical_page_num, content_text
            FROM extracted_units
            WHERE source_id = ANY(%s::uuid[])
              AND unit_type = 'footnote'
            ORDER BY physical_page_num, unit_id
            """,
            (source_ids,),
        ).fetchall()
        out: dict[str, list[FootnoteContext]] = {}
        for r in rows:
            key = f"{r['source_id']}:{r['physical_page_num']}"
            if (str(r["source_id"]), int(r["physical_page_num"])) in pages:
                out.setdefault(key, []).append(
                    FootnoteContext(
                        unit_id=UUID(str(r["unit_id"])),
                        source_id=UUID(str(r["source_id"])),
                        physical_page_num=int(r["physical_page_num"]),
                        content_text=str(r["content_text"]),
                    )
                )
        return out


def evaluate_retrieval_metrics(
    retriever: HybridRetriever,
    conn: psycopg.Connection,
    cases: list[tuple[str, set[UUID]]],
    *,
    thread_id: UUID | None = None,
    source_id: UUID | None = None,
    active_constraints: list[ActiveConstraint] | None = None,
    top_k: int = 5,
    use_reranker: bool = True,
) -> RetrievalMetrics:
    """Compute top-k precision, recall, MRR, and mean query latency_ms over labeled queries."""
    if not cases:
        return RetrievalMetrics(
            k=top_k, query_count=0, precision_at_k=0.0, recall_at_k=0.0, mrr=0.0, mean_latency_ms=0.0
        )

    precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    latencies: list[int] = []

    for query, relevant_ids in cases:
        res = retriever.retrieve(
            conn,
            query,
            thread_id=thread_id,
            source_id=source_id,
            active_constraints=active_constraints,
            top_k=top_k,
            use_reranker=use_reranker,
        )
        latencies.append(res.latency_ms)
        retrieved_ids = [c.chunk_id for c in res.chunks[:top_k]]
        hits = len(set(retrieved_ids) & relevant_ids)
        precisions.append(hits / len(retrieved_ids) if retrieved_ids else 0.0)
        recalls.append(hits / len(relevant_ids) if relevant_ids else 0.0)

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in relevant_ids:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(cases)
    return RetrievalMetrics(
        k=top_k,
        query_count=n,
        precision_at_k=round(sum(precisions) / n, 4),
        recall_at_k=round(sum(recalls) / n, 4),
        mrr=round(sum(rrs) / n, 4),
        mean_latency_ms=round(sum(latencies) / n, 2),
    )


def run_reranker_ablation(
    retriever: HybridRetriever,
    conn: psycopg.Connection,
    cases: list[tuple[str, set[UUID]]],
    *,
    thread_id: UUID | None = None,
    source_id: UUID | None = None,
    active_constraints: list[ActiveConstraint] | None = None,
    top_k: int = 5,
) -> RerankerAblationReport:
    """Compare HybridRetriever performance with vs. without BAAI/bge-reranker-base."""
    without_m = evaluate_retrieval_metrics(
        retriever,
        conn,
        cases,
        thread_id=thread_id,
        source_id=source_id,
        active_constraints=active_constraints,
        top_k=top_k,
        use_reranker=False,
    )
    with_m = evaluate_retrieval_metrics(
        retriever,
        conn,
        cases,
        thread_id=thread_id,
        source_id=source_id,
        active_constraints=active_constraints,
        top_k=top_k,
        use_reranker=True,
    )
    return RerankerAblationReport(
        with_reranker=with_m,
        without_reranker=without_m,
        delta_precision=round(with_m.precision_at_k - without_m.precision_at_k, 4),
        delta_recall=round(with_m.recall_at_k - without_m.recall_at_k, 4),
        delta_mrr=round(with_m.mrr - without_m.mrr, 4),
        delta_latency_ms=round(with_m.mean_latency_ms - without_m.mean_latency_ms, 2),
    )
