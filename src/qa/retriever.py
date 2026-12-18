"""Step 4: Hybrid dense + tsvector + pg_trgm + exact lookup retriever with RRF, BGE reranker, and table/footnote expansion."""

from __future__ import annotations

import json
import math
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

_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{0,7}[-_][A-Z0-9_-]*\d[\w-]*\b")
_COMPOUND_LABEL_RE = re.compile(
    r"\b(?:Figure|Table|Note|Plan|Annex|Appendix|Section|Chart|Schedule|Exhibit|Item|Clause|Part|Option|Tier|Phase|Step|Band)\s+(?:[A-Z]|\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_MONEY_NUM_RE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?%?")
_POSITIONAL_FINAL_RE = re.compile(r"\b(?:final|last)\s+page\b", re.IGNORECASE)
_POSITIONAL_FIRST_RE = re.compile(r"\bfirst\s+page\b", re.IGNORECASE)
_POSITIONAL_PAGE_NUM_RE = re.compile(r"\bpage\s+(\d{1,5})\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMAIL_INTENT_RE = re.compile(
    r"\b(?:email|emails|e-mail|thread|sender|recipient|subject|cc|bcc|"
    r"sent\s+(?:by|at|on|date|time)|deadline|due\s+date|approval|approved\s+by|"
    r"instruction|instructions|directive|directives|override|supersed\w*|"
    r"who\s+(?:sent|wrote|approved|requested|emailed))\b",
    re.IGNORECASE,
)

_MAX_RERANK_CANDIDATES = 20
_MAX_PAGE_FIGURES = 6  # extra rerank slots for same-page figure chunks (max 2 per page)
_MAX_TABLE_CONTEXT_CHARS = 2400
_MAX_TOTAL_TABLES_CHARS = 6000
# tables from sections the evidence refers to ("Note 10", "Annex C"): their own budget, so they are not crowded out
_MAX_REFERENCED_TABLES = 8
_MAX_REFERENCED_TABLES_PER_SECTION = 6
_MAX_REFERENCED_TABLES_CHARS = 6000
_MAX_REFERRED_ROWS = 1  # statement rows (Note column) followed per table: the one the query is about
# cross-encoder logit below which a table in a referenced section is plainly off-topic (long multi-part questions
# score even relevant tables around -1..2, unrelated ones -4..-9)
_REFERENCED_TABLE_MIN_SCORE = -3.0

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
    logical_table_id: UUID | None = None
    segment_order: int | None = None
    # set for a table pulled in because retrieved evidence refers to its section ("Note 10", "Annex C"):
    # the referring chunk (it ranks the table) and one stored chunk of the table (what the model cites)
    referenced_from_chunk_id: UUID | None = None
    citable_chunk_id: UUID | None = None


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


def merge_planned_retrievals(
    base: RetrievalResult,
    planned: list[RetrievalResult],
    *,
    per_query: int = 2,
    max_table_chars: int = _MAX_TOTAL_TABLES_CHARS,
    keep_head: int = 4,
) -> RetrievalResult:
    """Add each planned search's top `per_query` new chunks (with their parent tables while the table budget
    allows, and their footnotes) after the question's own top `keep_head` results and before the rest of them.
    Nothing is removed; the order matters because the synthesis prompt is trimmed from the end."""
    head, tail = list(base.chunks[:keep_head]), list(base.chunks[keep_head:])
    chunks: list[RetrievedChunk] = []
    seen = {c.chunk_id for c in base.chunks}
    tables = {t.table_id: t for t in base.parent_tables}
    table_chars = sum(len(t.markdown_text) for t in tables.values())
    footnotes = {f.unit_id: f for f in base.footnotes}
    for res in planned:
        res_tables = {t.table_id: t for t in res.parent_tables}
        added = 0
        for c in res.chunks:
            if added >= per_query:
                break
            if c.chunk_id in seen:
                continue
            chunks.append(c)
            seen.add(c.chunk_id)
            added += 1
            tbl = res_tables.get(c.parent_table_id) if c.parent_table_id else None
            if tbl is not None and tbl.table_id not in tables and table_chars + len(tbl.markdown_text) <= max_table_chars:
                tables[tbl.table_id] = tbl
                table_chars += len(tbl.markdown_text)
            footnotes.update({f.unit_id: f for f in c.linked_footnotes})
    return base.model_copy(
        update={"chunks": [*head, *chunks, *tail], "parent_tables": list(tables.values()),
                "footnotes": list(footnotes.values())}
    )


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


def _is_specific_numeric_token(val: str) -> bool:
    """Reject standalone 1-2 digit bare integers while keeping currency, decimals, %, and >=3-digit numbers."""
    digits_only = re.sub(r"\D", "", val)
    if not digits_only:
        return False
    has_currency = any(ch in val for ch in "$£€")
    has_decimal = "." in val
    has_percent = val.endswith("%")
    return has_currency or has_decimal or has_percent or len(digits_only) >= 3


def extract_exact_lookup_tokens(query: str) -> list[str]:
    """Extract compound labels, IDs, contacts, currency/decimals, and >=3-digit figures (never bare 1-2 digit ints)."""
    tokens: list[str] = []
    occupied_spans: list[tuple[int, int]] = []

    def _overlaps_occupied(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    def _append(tok: str) -> None:
        if tok and tok not in tokens:
            tokens.append(tok)

    for pattern in (_COMPOUND_LABEL_RE, _ID_RE, _EMAIL_RE, _PHONE_RE):
        for m in pattern.finditer(query):
            val = re.sub(r"\s+", " ", m.group(0).strip())
            if val:
                _append(val)
                occupied_spans.append(m.span())

    for m in _MONEY_NUM_RE.finditer(query):
        if _overlaps_occupied(*m.span()):
            continue
        val = m.group(0).strip()
        if not val or not _is_specific_numeric_token(val):
            continue
        _append(val)
        stripped = val.replace(",", "").lstrip("$£€")
        if stripped and stripped != val and _is_specific_numeric_token(stripped):
            _append(stripped)
    return tokens


def _exact_token_to_pg_regex(token: str) -> str:
    """Convert an exact token into a case-insensitive PostgreSQL POSIX word-boundary regex."""
    parts = [re.escape(part) for part in re.split(r"\s+", token.strip()) if part]
    body = r"\s+".join(parts)
    prefix = r"\m" if token[0].isalnum() else r"(?:^|[^A-Za-z0-9_])"
    suffix = r"\M" if token[-1].isalnum() else r"(?:$|[^A-Za-z0-9_])"
    return f"{prefix}{body}{suffix}"


def extract_positional_page_cues(query: str) -> tuple[bool, list[int]]:
    """Detect generic positional page references: ('final'/'last page', explicit page numbers)."""
    wants_final = bool(_POSITIONAL_FINAL_RE.search(query))
    pages: list[int] = []
    if _POSITIONAL_FIRST_RE.search(query):
        pages.append(1)
    for m in _POSITIONAL_PAGE_NUM_RE.finditer(query):
        page_num = int(m.group(1))
        if page_num >= 1 and page_num not in pages:
            pages.append(page_num)
    return wants_final, pages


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


def _extract_trgm_terms(query: str) -> list[str]:
    """Extract normalized tokens and adjacent joined pairs for concatenated-OCR trigram matching."""
    raw_words = [
        w.lower()
        for w in _WORD_RE.findall(query)
        if w.lower() not in _STOPWORDS and len(w) >= 3
    ]
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        if len(term) >= 3 and term not in seen:
            seen.add(term)
            terms.append(term)

    for w in raw_words:
        _add(w)
        _add(re.sub(r"[-_:.\s]+", "", w))

    for idx in range(len(raw_words) - 1):
        _add(re.sub(r"[-_:.\s]+", "", raw_words[idx] + raw_words[idx + 1]))

    return terms[:12]


def _configure_hnsw_search(conn: psycopg.Connection) -> None:
    """Safely raise HNSW search bounds when running inside a transaction."""
    if conn.autocommit:
        return
    for stmt in (
        "SET LOCAL hnsw.ef_search = 200",
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
    ):
        try:
            conn.execute("SAVEPOINT sp_hnsw_cfg")
            conn.execute(stmt)
            conn.execute("RELEASE SAVEPOINT sp_hnsw_cfg")
        except psycopg.Error:
            conn.execute("ROLLBACK TO SAVEPOINT sp_hnsw_cfg")
            conn.execute("RELEASE SAVEPOINT sp_hnsw_cfg")


def _query_asks_email_context(query: str) -> bool:
    """Return True only when the query explicitly targets email metadata, deadlines, approvals, or instructions."""
    return bool(_EMAIL_INTENT_RE.search(query))


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n or n <= 0:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _email_question_echo_overlap(query: str, email_text: str) -> float:
    """Measure n-gram overlap between query and an email chunk (especially echoed '?' sentences)."""
    q_tokens = _TOKEN_RE.findall(query.lower())
    if not q_tokens:
        return 0.0

    # Strip header tag "[Email #N | UTC: ...]" and prioritize interrogative lines
    body_lines = [ln.strip() for ln in email_text.splitlines() if ln.strip() and not ln.strip().startswith("[Email #")]
    body = " ".join(body_lines)
    if not body:
        return 0.0

    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", body) if s.strip()]
    q_sents = " ".join(s for s in sents if s.endswith("?"))

    def _calc_overlap(target_text: str) -> float:
        t_tokens = _TOKEN_RE.findall(target_text.lower())
        if not t_tokens:
            return 0.0
        if len(q_tokens) >= 3:
            q_bi = _ngrams(q_tokens, 2)
            t_bi = _ngrams(t_tokens, 2)
            bi_score = len(q_bi & t_bi) / max(1, len(q_bi))
            q_tri = _ngrams(q_tokens, 3)
            t_tri = _ngrams(t_tokens, 3)
            tri_score = len(q_tri & t_tri) / max(1, len(q_tri))
            return max(bi_score, tri_score)
        q_uni = set(q_tokens)
        t_uni = set(t_tokens)
        return len(q_uni & t_uni) / max(1, len(q_uni))

    full_overlap = _calc_overlap(body)
    q_only_overlap = _calc_overlap(q_sents) if q_sents else 0.0
    # Boost overlap signal if the match comes primarily from echoed question sentences
    return max(full_overlap, q_only_overlap)


_TERM_RE = re.compile(r"[a-z][a-z0-9]{2,}")
_TERM_STOPWORDS = _STOPWORDS | {
    "other", "its", "any", "each", "all", "not", "per", "but", "our", "their", "than", "also", "including",
    "explain", "provide", "identify", "analyse", "analyze", "compared", "between", "within", "year", "years",
}


def _content_terms(text: str | None) -> set[str]:
    """Lower-case content words of a query, row label or table, singularised ('assets' -> 'asset')."""
    out = set()
    for w in _TERM_RE.findall(str(text or "").lower()):
        if w in _TERM_STOPWORDS:
            continue
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _cap_parent_table_context(
    tbl: ParentTableContext,
    *,
    max_chars: int = _MAX_TABLE_CONTEXT_CHARS,
) -> ParentTableContext:
    """Bound expanded parent-table markdown/rows so synthesis context stays compact."""
    md = tbl.markdown_text or ""
    if len(md) <= max_chars:
        return tbl

    lines = md.splitlines()
    kept_lines: list[str] = []
    running = 0
    note = "\n... [table truncated to fit context budget]"
    budget = max(200, max_chars - len(note))
    for ln in lines:
        add_len = len(ln) + (1 if kept_lines else 0)
        if running + add_len > budget:
            break
        kept_lines.append(ln)
        running += add_len
    trimmed_md = ("\n".join(kept_lines) if kept_lines else md[:budget]) + note
    # Approximate proportional row cap on rows_json (markdown has 2 header/separator lines)
    max_data_rows = max(1, len(kept_lines) - 2) if kept_lines else 5
    return tbl.model_copy(
        update={
            "markdown_text": trimmed_md,
            "rows_json": tbl.rows_json[:max_data_rows],
        }
    )


def _extract_constraint_filters(
    constraints: list[ActiveConstraint] | None,
) -> tuple[set[str], set[str], set[str]]:
    """Return (excluded_attachment_filenames, excluded_phrases, preferred_phrases) from active constraints."""
    excluded_pdfs: set[str] = set()
    excluded_phrases: set[str] = set()
    preferred_phrases: set[str] = set()
    if not constraints:
        return excluded_pdfs, excluded_phrases, preferred_phrases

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
        for term in c.preferred_terms:
            t_low = term.strip().lower()
            if t_low and ".pdf" not in t_low:
                preferred_phrases.add(t_low)
    return excluded_pdfs, excluded_phrases, preferred_phrases


def _extract_excluded_filters(
    constraints: list[ActiveConstraint] | None,
) -> tuple[set[str], set[str]]:
    """Backwards-compatible wrapper returning (excluded_attachment_filenames, excluded_phrases)."""
    excluded_pdfs, excluded_phrases, _ = _extract_constraint_filters(constraints)
    return excluded_pdfs, excluded_phrases


def _contains_phrase(text: str, phrase: str) -> bool:
    """Match a constraint phrase cleanly using word/token boundaries."""
    if not text or not phrase:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE))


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

            # 1. Gather ranked candidate lists from all 4 signals + optional positional page cues
            dense_rows = self._dense_search(conn, query, scope_clause, scope_params, limit=pool_k)
            tsv_rows = self._tsvector_search(conn, query, scope_clause, scope_params, limit=pool_k)
            trgm_rows = self._trgm_search(conn, query, scope_clause, scope_params, limit=pool_k)
            exact_rows = self._exact_lookup_search(conn, query, scope_clause, scope_params, limit=pool_k)
            pos_rows = self._positional_search(conn, query, scope_clause, scope_params, limit=pool_k)

            # 2. Merge via Reciprocal Rank Fusion (RRF)
            rrf_k = 60.0
            weights = {
                "dense": 1.0,
                "tsvector": 1.0,
                "trgm": 0.85,
                "exact": 1.35,
                "positional": 1.50,
            }
            candidates: dict[str, dict[str, Any]] = {}
            scores: dict[str, float] = {}
            signals: dict[str, list[str]] = {}

            for sig_name, rows in (
                ("dense", dense_rows),
                ("tsvector", tsv_rows),
                ("trgm", trgm_rows),
                ("exact", exact_rows),
                ("positional", pos_rows),
            ):
                w = weights[sig_name]
                for rank, row in enumerate(rows, start=1):
                    cid = str(row["chunk_id"])
                    candidates.setdefault(cid, row)
                    scores[cid] = scores.get(cid, 0.0) + (w / (rrf_k + rank))
                    sig_list = signals.setdefault(cid, [])
                    if sig_name not in sig_list:
                        sig_list.append(sig_name)

            # 3. Hard-exclude explicitly superseded PDF attachments; soft-rank non-PDF phrase constraints
            # so comparison tables (containing both excluded & preferred terms) and unrelated PDFs with
            # incidental words (e.g., "Encryption Standard") are never dropped blindly.
            excluded_pdfs, excluded_phrases, preferred_phrases = _extract_constraint_filters(
                active_constraints
            )
            filtered_cids: list[str] = []
            for cid, row in candidates.items():
                att_name = str(row.get("attachment_filename") or "").lower()
                meta = row.get("metadata_json") or {}
                if not att_name and isinstance(meta, dict):
                    att_name = str(meta.get("attachment_filename") or "").lower()
                if att_name and att_name in excluded_pdfs:
                    continue
                filtered_cids.append(cid)

            filtered_cids.sort(key=lambda c: scores[c], reverse=True)

            # Check whether this thread/scope has indexed PDF attachment chunks
            has_pdf_chunks = any(
                candidates[c].get("chunk_type") != "email_message" for c in filtered_cids
            )
            if not has_pdf_chunks:
                has_pdf_row = conn.execute(
                    f"""
                    SELECT 1 FROM chunks c
                    WHERE {scope_clause} AND c.chunk_type <> 'email_message'
                    LIMIT 1
                    """,
                    scope_params,
                ).fetchone()
                has_pdf_chunks = has_pdf_row is not None

            is_email_intent = _query_asks_email_context(query)

            # Down-weight email_message chunks echoing the question and score constraint affinity
            email_echo_overlap: dict[str, float] = {}
            constraint_delta: dict[str, float] = {}
            adjusted_scores = dict(scores)
            for cid in filtered_cids:
                row = candidates[cid]
                ctype = row.get("chunk_type")
                text = str(row.get("content_text") or "")
                if ctype == "email_message":
                    if has_pdf_chunks and not is_email_intent:
                        ov = _email_question_echo_overlap(query, text)
                        email_echo_overlap[cid] = ov
                        factor = max(0.10, 0.65 - 0.55 * ov) if ov >= 0.30 else 0.75
                        adjusted_scores[cid] = scores[cid] * factor
                elif preferred_phrases or excluded_phrases:
                    has_pref = any(_contains_phrase(text, p) for p in preferred_phrases)
                    has_excl = any(_contains_phrase(text, p) for p in excluded_phrases)
                    if has_pref:
                        adjusted_scores[cid] = scores[cid] * 1.35
                        constraint_delta[cid] = 0.50
                    elif has_excl:
                        adjusted_scores[cid] = scores[cid] * 0.55
                        constraint_delta[cid] = -0.35

            ordered_cids = sorted(filtered_cids, key=lambda c: adjusted_scores[c], reverse=True)

            # Reserve majority of rerank slots for PDF chunks when PDFs are present & query isn't email-specific,
            # ensure positional-cue chunks enter the rerank pool when requested, and strictly cap to <= 20.
            pos_pool = [c for c in ordered_cids if "positional" in signals.get(c, ())]
            reserved_pos = pos_pool[: min(len(pos_pool), 4)]
            if has_pdf_chunks and not is_email_intent:
                pdf_pool = [c for c in ordered_cids if candidates[c].get("chunk_type") != "email_message"]
                min_pdf_rerank = min(len(pdf_pool), max(1, math.ceil(_MAX_RERANK_CANDIDATES * 0.8)))
                rerank_cids = list(reserved_pos)
                already_pos = set(rerank_cids)
                for c in pdf_pool:
                    if len(rerank_cids) >= min_pdf_rerank:
                        break
                    if c not in already_pos:
                        rerank_cids.append(c)
                        already_pos.add(c)
                remaining_needed = _MAX_RERANK_CANDIDATES - len(rerank_cids)
                if remaining_needed > 0:
                    already = set(rerank_cids)
                    rest = [c for c in ordered_cids if c not in already]
                    rerank_cids.extend(rest[:remaining_needed])
                rerank_cids = rerank_cids[:_MAX_RERANK_CANDIDATES]
            else:
                rerank_cids = list(dict.fromkeys([*reserved_pos, *ordered_cids]))[:_MAX_RERANK_CANDIDATES]

            # 3b. A diagram's box labels rarely repeat the question's words; its caption, legend and nearby prose
            # do. Pull figure chunks of shortlisted pages into the rerank pool at their page's score.
            page_best: dict[tuple[str, int], str] = {}
            for c in rerank_cids:
                row = candidates[c]
                if row.get("source_id") is not None and row.get("physical_page_num") is not None:
                    page_best.setdefault((str(row["source_id"]), int(row["physical_page_num"])), c)
            if page_best:
                page_rank = {page: rerank_cids.index(anchor) for page, anchor in page_best.items()}
                fig_rows = self._page_figure_search(conn, list(page_best), scope_clause, scope_params)
                # best-ranked pages first; a page of many small figure tiles gets no more than its share
                fig_rows.sort(key=lambda r: page_rank[(str(r["source_id"]), int(r["physical_page_num"]))])
                added = 0
                per_page: dict[tuple[str, int], int] = {}
                for row in fig_rows:
                    cid = str(row["chunk_id"])
                    page = (str(row["source_id"]), int(row["physical_page_num"]))
                    if cid in candidates or added >= _MAX_PAGE_FIGURES or per_page.get(page, 0) >= 2:
                        continue
                    added += 1
                    per_page[page] = per_page.get(page, 0) + 1
                    anchor = page_best[page]
                    candidates[cid] = row
                    scores[cid] = scores[anchor]
                    adjusted_scores[cid] = adjusted_scores[anchor] - 1e-6
                    signals[cid] = ["page_figure"]
                    rerank_cids.append(cid)

            # 4. Local cross-encoder reranking (BAAI/bge-reranker-base, capped to <= 20 candidates)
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

            def _final_rank_key(cid: str) -> tuple[int, float]:
                sig_list = signals.get(cid, ())
                exact_bonus = 0.25 if "exact" in sig_list else 0.0
                pos_bonus = 0.50 if "positional" in sig_list else 0.0
                c_delta = constraint_delta.get(cid, 0.0)
                echo_penalty = 0.0
                if has_pdf_chunks and not is_email_intent and candidates[cid].get("chunk_type") == "email_message":
                    ov = email_echo_overlap.get(cid, 0.0)
                    echo_penalty = 0.75 + (2.0 * ov)
                if cid in rerank_scores:
                    return (
                        1,
                        rerank_scores[cid]
                        + (adjusted_scores[cid] * 2.0)
                        + exact_bonus
                        + pos_bonus
                        + c_delta
                        - echo_penalty,
                    )
                return (0, adjusted_scores[cid] + exact_bonus + pos_bonus + c_delta - echo_penalty)

            # Sort candidate pool by final rank, then enforce >= 80% non-email slots when applicable
            rank_pool = list(dict.fromkeys([*rerank_cids, *ordered_cids[: max(top_k, pool_k)]]))
            rank_pool.sort(key=_final_rank_key, reverse=True)

            target_k = min(top_k, len(rank_pool))
            if has_pdf_chunks and not is_email_intent and target_k > 0:
                pdf_ranked = [c for c in rank_pool if candidates[c].get("chunk_type") != "email_message"]
                min_pdf_slots = min(len(pdf_ranked), math.ceil(target_k * 0.8))
                selected_set: list[str] = pdf_ranked[:min_pdf_slots]
                chosen = set(selected_set)
                for c in rank_pool:
                    if len(selected_set) >= target_k:
                        break
                    if c not in chosen:
                        selected_set.append(c)
                        chosen.add(c)
                selected_cids = selected_set[:target_k]
            else:
                selected_cids = rank_pool[:target_k]

            # 5. Expand full parent tables (bounded to protect synthesis token budget) and linked footnotes
            raw_table_map = self._fetch_parent_tables(
                conn,
                [
                    UUID(str(candidates[c]["parent_table_id"]))
                    for c in selected_cids
                    if candidates[c].get("parent_table_id")
                ],
            )
            table_map = {
                tid_key: _cap_parent_table_context(tbl, max_chars=_MAX_TABLE_CONTEXT_CHARS)
                for tid_key, tbl in raw_table_map.items()
            }
            footnote_map = self._fetch_footnotes_for_chunks(
                conn,
                [candidates[c] for c in selected_cids],
                table_map,
            )

            result_chunks: list[RetrievedChunk] = []
            seen_tables: dict[str, ParentTableContext] = {}
            seen_tables_chars = 0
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
                    tbl_id_str = str(parent_tbl.table_id)
                    if tbl_id_str not in seen_tables and seen_tables_chars < _MAX_TOTAL_TABLES_CHARS:
                        remaining_chars = _MAX_TOTAL_TABLES_CHARS - seen_tables_chars
                        bounded_tbl = (
                            _cap_parent_table_context(parent_tbl, max_chars=remaining_chars)
                            if len(parent_tbl.markdown_text) > remaining_chars
                            else parent_tbl
                        )
                        seen_tables[tbl_id_str] = bounded_tbl
                        seen_tables_chars += len(bounded_tbl.markdown_text)
                        parent_tbl = bounded_tbl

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

            # Expand sibling segments belonging to matched multi-page logical tables within token budget
            matched_logical_ids = [
                t.logical_table_id
                for t in seen_tables.values()
                if t.logical_table_id is not None
            ]
            if matched_logical_ids and seen_tables_chars < _MAX_TOTAL_TABLES_CHARS:
                sib_tables = self._fetch_logical_sibling_tables(conn, matched_logical_ids)
                for sib_tbl in sib_tables:
                    sib_id_str = str(sib_tbl.table_id)
                    if sib_id_str in seen_tables or seen_tables_chars >= _MAX_TOTAL_TABLES_CHARS:
                        continue
                    remaining_chars = _MAX_TOTAL_TABLES_CHARS - seen_tables_chars
                    bounded_sib = _cap_parent_table_context(sib_tbl, max_chars=remaining_chars)
                    if not bounded_sib.markdown_text:
                        continue
                    seen_tables[sib_id_str] = bounded_sib
                    seen_tables_chars += len(bounded_sib.markdown_text)

        result = RetrievalResult(
            query=query,
            chunks=result_chunks,
            parent_tables=list(seen_tables.values()),
            footnotes=list(seen_footnotes.values()),
            excluded_attachments=sorted(excluded_pdfs),
            used_reranker=bool(rerank_scores),
            latency_ms=total_timer.latency_ms,
        )
        return self.add_referenced_tables(conn, query, result)

    def add_referenced_tables(
        self, conn: psycopg.Connection, query: str, result: RetrievalResult
    ) -> RetrievalResult:
        """Add the tables of sections the result's chunks refer to. Run again after merging several searches, so a
        reference that only a later search retrieved is followed too."""
        seen = {str(t.table_id): t for t in result.parent_tables}
        extra = self._fetch_referenced_tables(conn, query, result.chunks, seen)
        if not extra:
            return result
        return result.model_copy(update={"parent_tables": [*result.parent_tables, *extra]})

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

    @staticmethod
    def _page_figure_search(
        conn: psycopg.Connection,
        pages: list[tuple[str, int]],
        scope_clause: str,
        scope_params: list[Any],
    ) -> list[dict[str, Any]]:
        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename, 0.0 AS score
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause} AND c.chunk_type = 'figure'
              AND (c.source_id, c.physical_page_num) IN (
                  SELECT * FROM unnest(%s::uuid[], %s::int[])
              )
            ORDER BY c.physical_page_num, c.chunk_id
            """,
            (*scope_params, [p[0] for p in pages], [p[1] for p in pages]),
        ).fetchall()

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
        _configure_hnsw_search(conn)
        if scope_params:
            # Materialize the thread/source slice first so global HNSW post-filter starvation
            # cannot crowd out small threads when large unrelated threads dominate chunks.
            return conn.execute(
                f"""
                WITH scoped_chunks AS MATERIALIZED (
                    SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                           c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                           s.attachment_filename, c.embedding
                    FROM chunks c
                    LEFT JOIN sources s ON s.source_id = c.source_id
                    WHERE {scope_clause} AND c.embedding IS NOT NULL
                )
                SELECT chunk_id, thread_id, source_id, physical_page_num,
                       chunk_type, parent_table_id, content_text, metadata_json,
                       attachment_filename,
                       (1.0 - (embedding <=> %s::vector)) AS score
                FROM scoped_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (*scope_params, q_vec, q_vec, limit),
            ).fetchall()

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
        terms = _extract_trgm_terms(query)
        if not terms:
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

        return conn.execute(
            f"""
            WITH scoped AS MATERIALIZED (
                SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                       c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                       s.attachment_filename,
                       regexp_replace(c.content_text, '[-_:.\\s]+', '', 'g') AS norm_text,
                       GREATEST(similarity(c.content_text, %s), word_similarity(%s, c.content_text)) AS full_score
                FROM chunks c
                LEFT JOIN sources s ON s.source_id = c.source_id
                WHERE {scope_clause}
            ),
            scored AS (
                SELECT sc.chunk_id, sc.thread_id, sc.source_id, sc.physical_page_num,
                       sc.chunk_type, sc.parent_table_id, sc.content_text, sc.metadata_json,
                       sc.attachment_filename,
                       sc.full_score,
                       COALESCE(
                           MAX(GREATEST(word_similarity(t.term, sc.content_text), word_similarity(t.term, sc.norm_text))),
                           0.0
                       ) AS best_term_score,
                       COUNT(*) FILTER (
                           WHERE GREATEST(word_similarity(t.term, sc.content_text), word_similarity(t.term, sc.norm_text)) >= 0.45
                       ) AS matched_terms
                FROM scoped sc
                CROSS JOIN UNNEST(%s::text[]) AS t(term)
                GROUP BY sc.chunk_id, sc.thread_id, sc.source_id, sc.physical_page_num,
                         sc.chunk_type, sc.parent_table_id, sc.content_text, sc.metadata_json,
                         sc.attachment_filename, sc.full_score
            )
            SELECT chunk_id, thread_id, source_id, physical_page_num,
                   chunk_type, parent_table_id, content_text, metadata_json,
                   attachment_filename,
                   GREATEST(
                       full_score,
                       best_term_score * (0.7 + 0.3 * LEAST(matched_terms::float / %s::float, 1.0))
                   ) AS score
            FROM scored
            WHERE full_score > 0.15 OR best_term_score >= 0.45
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, query, *scope_params, terms, len(terms), limit),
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
        patterns = [_exact_token_to_pg_regex(tok) for tok in tokens]
        match_exprs = [
            "(CASE WHEN (c.content_text ~* %s OR regexp_replace(c.content_text, ',', '', 'g') ~* %s) THEN 1 ELSE 0 END)"
            for _ in patterns
        ]
        match_count_sql = " + ".join(match_exprs)
        regex_clauses = " OR ".join(
            "(c.content_text ~* %s OR regexp_replace(c.content_text, ',', '', 'g') ~* %s)"
            for _ in patterns
        )
        score_params: list[Any] = []
        filter_params: list[Any] = []
        for pat in patterns:
            score_params.extend([pat, pat])
            filter_params.extend([pat, pat])

        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename,
                   ({match_count_sql})::float AS score
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause} AND ({regex_clauses})
            ORDER BY score DESC,
                     (c.chunk_type <> 'email_message') DESC,
                     c.physical_page_num ASC NULLS LAST,
                     c.chunk_id ASC
            LIMIT %s
            """,
            (*score_params, *scope_params, *filter_params, limit),
        ).fetchall()

    @staticmethod
    def _positional_search(
        conn: psycopg.Connection,
        query: str,
        scope_clause: str,
        scope_params: list[Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        wants_final, explicit_pages = extract_positional_page_cues(query)
        if not wants_final and not explicit_pages:
            return []

        pos_conditions: list[str] = []
        pos_params: list[Any] = []
        if wants_final:
            pos_conditions.append(
                """
                c.physical_page_num = (
                    SELECT MAX(c2.physical_page_num)
                    FROM chunks c2
                    WHERE c2.source_id = c.source_id
                      AND c2.physical_page_num IS NOT NULL
                )
                """
            )
        if explicit_pages:
            pos_conditions.append("c.physical_page_num = ANY(%s::int[])")
            pos_params.append(explicit_pages)

        pos_where = " OR ".join(pos_conditions)
        return conn.execute(
            f"""
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename,
                   1.0::float AS score
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE {scope_clause}
              AND c.source_id IS NOT NULL
              AND c.physical_page_num IS NOT NULL
              AND ({pos_where})
            ORDER BY c.physical_page_num DESC,
                     (c.chunk_type = 'table_row_group') DESC,
                     c.chunk_id ASC
            LIMIT %s
            """,
            (*scope_params, *pos_params, limit),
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
            SELECT st.table_id, st.source_id, st.physical_page_num, st.table_title,
                   st.flattened_headers, st.rows_json, st.markdown_text, st.detected_unit,
                   st.integrity_status, st.logical_table_id, ts.segment_order
            FROM structured_tables st
            LEFT JOIN table_segments ts ON ts.table_id = st.table_id
            WHERE st.table_id = ANY(%s::uuid[])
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
                logical_table_id=UUID(str(r["logical_table_id"])) if r.get("logical_table_id") else None,
                segment_order=int(r["segment_order"]) if r.get("segment_order") is not None else None,
            )
            out[str(tbl.table_id)] = tbl
        return out

    def _fetch_referenced_tables(
        self,
        conn: psycopg.Connection,
        query: str,
        chunks: list[RetrievedChunk],
        seen_tables: dict[str, ParentTableContext],
    ) -> list[ParentTableContext]:
        """Tables of the sections retrieved evidence refers to ("see Note 10", "Annex C", a statement row's Note
        column), scored against the query by the same cross-encoder that ranks chunks, each ranked with the chunk
        that refers to it."""
        if not chunks:
            return []
        rank_of_chunk = {str(c.chunk_id): i for i, c in enumerate(chunks)}
        chunk_of_table: dict[str, str] = {}
        for c in chunks:
            if c.parent_table_id is not None:
                chunk_of_table.setdefault(str(c.parent_table_id), str(c.chunk_id))
        refs = conn.execute(
            """
            SELECT source_id, from_chunk_id, from_table_id, row_label, target_start_page, target_end_page
            FROM section_references
            WHERE from_chunk_id = ANY(%s::uuid[]) OR from_table_id = ANY(%s::uuid[])
            """,
            (list(rank_of_chunk), list(chunk_of_table)),
        ).fetchall()
        if not refs:
            return []

        q_terms = _content_terms(query)
        # a statement table refers to many notes: follow only its rows that share a word with the query, and of
        # those the _MAX_REFERRED_ROWS the cross-encoder ranks highest
        row_refs = [r for r in refs if r["row_label"] is not None and _content_terms(r["row_label"]) & q_terms]
        labels = list(dict.fromkeys(str(r["row_label"]) for r in row_refs))
        label_scores = self._rerank_candidates(query, labels, labels, source_id=None, conn=conn) if labels else {}
        keep_rows: set[tuple[str, str]] = set()
        for tid in {str(r["from_table_id"]) for r in row_refs}:
            mine = list(dict.fromkeys(str(r["row_label"]) for r in row_refs if str(r["from_table_id"]) == tid))
            mine.sort(key=lambda lab: -label_scores.get(lab, 0.0))
            keep_rows |= {(tid, lab) for lab in mine[:_MAX_REFERRED_ROWS]}
        sections: dict[tuple[str, int, int], str] = {}  # target section -> best-ranked referring chunk
        for r in refs:
            if r["row_label"] is not None and (str(r["from_table_id"]), str(r["row_label"])) not in keep_rows:
                continue
            referrer = str(r["from_chunk_id"]) if r["from_chunk_id"] else chunk_of_table[str(r["from_table_id"])]
            key = (str(r["source_id"]), int(r["target_start_page"]), int(r["target_end_page"]))
            if key not in sections or rank_of_chunk[referrer] < rank_of_chunk[sections[key]]:
                sections[key] = referrer
        if not sections:
            return []

        candidates: list[tuple[dict[str, Any], str, tuple[str, int, int]]] = []
        for (sid, start, end), referrer in sections.items():
            rows = conn.execute(
                """
                SELECT st.table_id, st.source_id, st.physical_page_num, st.table_title, st.flattened_headers,
                       st.rows_json, st.markdown_text, st.detected_unit, st.integrity_status, st.logical_table_id,
                       ts.segment_order, cc.chunk_id AS citable_chunk_id, cc.content_text AS citable_text
                FROM structured_tables st
                LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
                LEFT JOIN table_segments ts ON ts.table_id = st.table_id
                JOIN LATERAL (
                    SELECT c.chunk_id, c.content_text FROM chunks c WHERE c.parent_table_id = st.table_id
                    ORDER BY (c.metadata_json->>'row_start')::int NULLS FIRST LIMIT 1
                ) cc ON TRUE
                WHERE st.source_id = %s AND st.physical_page_num BETWEEN %s AND %s
                  AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
                """,
                (sid, start, end),
            ).fetchall()
            candidates += [(r, referrer, (sid, start, end)) for r in rows if str(r["table_id"]) not in seen_tables]
        uniq = {str(c[0]["table_id"]): c for c in candidates}
        if not uniq:
            return []
        tids = list(uniq)
        # the chunk text carries the section heading ("10. Net pension asset"), which the bare table lacks
        scores = self._rerank_candidates(
            query, [str(uniq[t][0]["citable_text"] or "")[:2000] for t in tids], tids,
            source_id=None, conn=conn,
        )
        # the document itself names the section, so its best table always comes; the score only drops the
        # section's other tables that are plainly off the query's topic (a section's page range can overrun)
        best_of_section: dict[tuple[str, int, int], str] = {}
        for t in tids:
            sec = uniq[t][2]
            if sec not in best_of_section or scores.get(t, 0.0) > scores.get(best_of_section[sec], 0.0):
                best_of_section[sec] = t
        keep = set(best_of_section.values()) | {t for t in tids if scores.get(t, 0.0) > _REFERENCED_TABLE_MIN_SCORE}
        chosen = sorted(keep, key=lambda t: (rank_of_chunk[uniq[t][1]], int(uniq[t][0]["physical_page_num"]),
                                             -scores.get(t, 0.0)))

        out: list[ParentTableContext] = []
        per_section: dict[tuple[str, int, int], int] = {}
        used_chars = 0
        for t in chosen:
            r, referrer, sec = uniq[t]
            if len(out) >= _MAX_REFERENCED_TABLES or used_chars >= _MAX_REFERENCED_TABLES_CHARS:
                break
            if per_section.get(sec, 0) >= _MAX_REFERENCED_TABLES_PER_SECTION:
                continue
            headers = json.loads(r["flattened_headers"]) if isinstance(r["flattened_headers"], str) else r["flattened_headers"]
            data = json.loads(r["rows_json"]) if isinstance(r["rows_json"], str) else r["rows_json"]
            tbl = _cap_parent_table_context(
                ParentTableContext(
                    table_id=UUID(str(r["table_id"])),
                    source_id=UUID(str(r["source_id"])),
                    physical_page_num=int(r["physical_page_num"]),
                    table_title=r["table_title"],
                    flattened_headers=list(headers or []),
                    rows_json=[[str(c) for c in row] for row in (data or [])],
                    markdown_text=str(r["markdown_text"] or ""),
                    detected_unit=r["detected_unit"],
                    integrity_status=str(r["integrity_status"] or "valid"),
                    logical_table_id=UUID(str(r["logical_table_id"])) if r.get("logical_table_id") else None,
                    segment_order=int(r["segment_order"]) if r.get("segment_order") is not None else None,
                    referenced_from_chunk_id=UUID(referrer),
                    citable_chunk_id=UUID(str(r["citable_chunk_id"])),
                ),
                max_chars=min(_MAX_TABLE_CONTEXT_CHARS, _MAX_REFERENCED_TABLES_CHARS - used_chars),
            )
            if not tbl.markdown_text:
                continue
            out.append(tbl)
            per_section[sec] = per_section.get(sec, 0) + 1
            used_chars += len(tbl.markdown_text)
        return self._with_referenced_siblings(conn, out, {**seen_tables, **{str(t.table_id): t for t in out}})

    @classmethod
    def _with_referenced_siblings(
        cls,
        conn: psycopg.Connection,
        tables: list[ParentTableContext],
        seen_tables: dict[str, ParentTableContext],
    ) -> list[ParentTableContext]:
        """A referenced table split across pages comes with its other halves, ranked and cited with it."""
        by_lid = {str(t.logical_table_id): t for t in tables if t.logical_table_id is not None}
        if not by_lid:
            return tables
        have = {str(t.table_id) for t in tables} | set(seen_tables)
        extra = [
            sib.model_copy(update={"referenced_from_chunk_id": by_lid[str(sib.logical_table_id)].referenced_from_chunk_id,
                                   "citable_chunk_id": by_lid[str(sib.logical_table_id)].citable_chunk_id})
            for sib in cls._fetch_logical_sibling_tables(conn, [UUID(lid) for lid in by_lid])
            if str(sib.table_id) not in have
        ]
        return [*tables, *(_cap_parent_table_context(t) for t in extra)]

    @staticmethod
    def _fetch_logical_sibling_tables(
        conn: psycopg.Connection,
        logical_table_ids: list[UUID],
    ) -> list[ParentTableContext]:
        if not logical_table_ids:
            return []
        unique_lids = [str(lid) for lid in dict.fromkeys(logical_table_ids)]
        rows = conn.execute(
            """
            SELECT st.table_id, st.source_id, st.physical_page_num, st.table_title,
                   st.flattened_headers, st.rows_json, st.markdown_text, st.detected_unit,
                   st.integrity_status, st.logical_table_id, ts.segment_order
            FROM table_segments ts
            JOIN structured_tables st ON st.table_id = ts.table_id
            WHERE ts.logical_table_id = ANY(%s::uuid[])
            ORDER BY ts.logical_table_id, ts.segment_order ASC
            """,
            (unique_lids,),
        ).fetchall()
        out: list[ParentTableContext] = []
        for r in rows:
            headers = r["flattened_headers"]
            if isinstance(headers, str):
                headers = json.loads(headers)
            data_rows = r["rows_json"]
            if isinstance(data_rows, str):
                data_rows = json.loads(data_rows)
            out.append(
                ParentTableContext(
                    table_id=UUID(str(r["table_id"])),
                    source_id=UUID(str(r["source_id"])),
                    physical_page_num=int(r["physical_page_num"]),
                    table_title=r["table_title"],
                    flattened_headers=list(headers or []),
                    rows_json=[[str(c) for c in row] for row in (data_rows or [])],
                    markdown_text=str(r["markdown_text"] or ""),
                    detected_unit=r["detected_unit"],
                    integrity_status=str(r["integrity_status"] or "valid"),
                    logical_table_id=UUID(str(r["logical_table_id"])) if r.get("logical_table_id") else None,
                    segment_order=int(r["segment_order"]) if r.get("segment_order") is not None else None,
                )
            )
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
            SELECT eu.unit_id, eu.source_id, eu.physical_page_num, eu.content_text
            FROM extracted_units eu
            LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
            WHERE eu.source_id = ANY(%s::uuid[])
              AND eu.unit_type = 'footnote'
              AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
            ORDER BY eu.physical_page_num, eu.unit_id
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
