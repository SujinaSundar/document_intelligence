"""Step 4: Deterministic-first AnswerVerifier, QA synthesis, and answers table persistence."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Callable, Literal
from uuid import UUID, uuid4

import httpx
import psycopg
from pydantic import BaseModel, Field, ValidationError

from src.config import Settings, get_settings
from src.qa.calculator import (
    CalculationError,
    CalculationPlan,
    CalculationResult,
    execute_calculation_plan,
)
from src.qa.retriever import HybridRetriever, RetrievalResult
from src.qa.thread_resolver import ThreadResolution, ThreadResolver
from src.telemetry import StageTimer, TelemetryLogger


class ReportedValue(BaseModel):
    """Verbatim reported value grounded to a specific DB chunk."""

    label: str
    raw_text: str
    unit: str | None = None
    entity: str | None = None
    period: str | None = None
    chunk_id: UUID


class CandidateAnswer(BaseModel):
    """Structured answer candidate (from AI synthesis or deterministic extraction) prior to verification."""

    question_text: str
    answer_text: str
    is_supported: bool = True
    reported_values: list[ReportedValue] = Field(default_factory=list)
    calculation_plan: CalculationPlan | None = None
    cited_chunk_ids: list[UUID] = Field(default_factory=list)


class VerifierCheckResult(BaseModel):
    """Explicit deterministic verification checklist (zero AI calls)."""

    passed: bool
    checks: dict[str, bool] = Field(default_factory=dict)
    failure_reasons: list[str] = Field(default_factory=list)


class VerifiedAnswer(BaseModel):
    """Final verified or explicitly UNSUPPORTED answer persisted in the answers table."""

    answer_id: UUID = Field(default_factory=uuid4)
    thread_id: UUID | None = None
    source_id: UUID | None = None
    question_text: str
    origin: Literal["email_extracted", "ad_hoc"] = "ad_hoc"
    status: Literal["VERIFIED", "UNSUPPORTED"]
    answer_text: str
    reported_values: list[ReportedValue] = Field(default_factory=list)
    calculation_plan: CalculationPlan | None = None
    calculated_result: CalculationResult | None = None
    cited_chunk_ids: list[UUID] = Field(default_factory=list)
    verifier_checks: VerifierCheckResult


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _text_contains_verbatim(haystack: str, needle: str) -> bool:
    """Check verbatim presence with whitespace normalization and comma-insensitive numeric match."""
    n = _norm_ws(needle)
    if not n:
        return True
    h = _norm_ws(haystack)
    if n in h:
        return True
    # Also check accounting negative notation ($500) <-> -$500 and comma stripping
    h_no_comma = h.replace(",", "")
    n_no_comma = n.replace(",", "")
    if n_no_comma in h_no_comma:
        return True
    if n_no_comma.startswith("-"):
        unsigned = n_no_comma[1:].strip()
        if f"({unsigned})" in h_no_comma:
            return True
    return False


def _is_negative_raw(raw_text: str) -> bool:
    s = raw_text.strip()
    return s.startswith("-") or (s.startswith("(") and s.endswith(")"))


class AnswerVerifier:
    """Deterministic-first verifier: zero AI verification calls, never drops valid evidence-backed answers."""

    def verify(
        self,
        conn: psycopg.Connection,
        candidate: CandidateAnswer,
        *,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        resolution: ThreadResolution | None = None,
        origin: Literal["email_extracted", "ad_hoc"] = "ad_hoc",
    ) -> VerifiedAnswer:
        """Run deterministic DB, verbatim, constraint/entity/period/unit/sign, and AST math checks."""
        checks: dict[str, bool] = {
            "chunks_exist_in_db": False,
            "verbatim_value_fidelity": True,
            "constraint_and_context_alignment": True,
            "ast_math_recomputation": True,
        }
        failures: list[str] = []
        calc_result: CalculationResult | None = None

        if not candidate.is_supported or not candidate.cited_chunk_ids:
            failures.append("missing_or_insufficient_evidence")
            return self._build_result(
                candidate=candidate,
                thread_id=thread_id,
                source_id=source_id,
                origin=origin,
                status="UNSUPPORTED",
                answer_text=candidate.answer_text or "UNSUPPORTED: No supporting evidence found.",
                calc_result=None,
                checks=checks,
                failures=failures,
            )

        # 1. Chunk existence in PostgreSQL (and scope verification)
        cited_strs = [str(cid) for cid in dict.fromkeys(candidate.cited_chunk_ids)]
        rows = conn.execute(
            """
            SELECT c.chunk_id, c.thread_id, c.source_id, c.physical_page_num,
                   c.chunk_type, c.parent_table_id, c.content_text, c.metadata_json,
                   s.attachment_filename
            FROM chunks c
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE c.chunk_id = ANY(%s::uuid[])
            """,
            (cited_strs,),
        ).fetchall()

        db_chunks: dict[str, dict[str, Any]] = {str(r["chunk_id"]): r for r in rows}
        missing_cids = [cid for cid in cited_strs if cid not in db_chunks]
        if missing_cids:
            failures.append(f"cited_chunks_not_found_in_db:{','.join(missing_cids)}")
        else:
            # Verify cited chunks belong to the target thread_id / source_id if scoped
            out_of_scope = []
            for cid, r in db_chunks.items():
                if thread_id is not None and r["thread_id"] is not None and str(r["thread_id"]) != str(thread_id):
                    out_of_scope.append(cid)
                elif thread_id is None and source_id is not None and str(r["source_id"]) != str(source_id):
                    out_of_scope.append(cid)
            if out_of_scope:
                failures.append(f"cited_chunks_out_of_scope:{','.join(out_of_scope)}")
            else:
                checks["chunks_exist_in_db"] = True

        # Load any parent structured_tables referenced by cited chunks for full-table fidelity
        parent_tids = [
            str(r["parent_table_id"])
            for r in db_chunks.values()
            if r.get("parent_table_id") is not None
        ]
        parent_tables_by_id: dict[str, str] = {}
        if parent_tids:
            t_rows = conn.execute(
                "SELECT table_id, table_title, markdown_text, detected_unit FROM structured_tables WHERE table_id = ANY(%s::uuid[])",
                (parent_tids,),
            ).fetchall()
            for tr in t_rows:
                parent_tables_by_id[str(tr["table_id"])] = (
                    f"{tr['table_title'] or ''} {tr['detected_unit'] or ''} {tr['markdown_text'] or ''}"
                )

        def _chunk_corpus(cid_str: str) -> str:
            r = db_chunks.get(cid_str)
            if not r:
                return ""
            parts = [str(r["content_text"] or "")]
            ptid = str(r["parent_table_id"]) if r.get("parent_table_id") else None
            if ptid and ptid in parent_tables_by_id:
                parts.append(parent_tables_by_id[ptid])
            meta = r.get("metadata_json") or {}
            if isinstance(meta, dict):
                parts.append(str(meta.get("heading_path") or ""))
                parts.append(str(meta.get("table_title") or ""))
            return "\n".join(parts)

        # 2. Verbatim value fidelity & sign/entity/period alignment
        for rv in candidate.reported_values:
            cid_str = str(rv.chunk_id)
            if cid_str not in db_chunks:
                checks["verbatim_value_fidelity"] = False
                failures.append(f"reported_value_missing_chunk:{rv.label}:{cid_str}")
                continue
            corpus = _chunk_corpus(cid_str)
            if not _text_contains_verbatim(corpus, rv.raw_text):
                checks["verbatim_value_fidelity"] = False
                failures.append(f"reported_value_not_verbatim:{rv.label}={rv.raw_text}")
                continue
            # Sign check: if negative reported, source must contain negative/parenthesized form
            if _is_negative_raw(rv.raw_text) and "-" not in corpus and "(" not in corpus:
                checks["constraint_and_context_alignment"] = False
                failures.append(f"sign_mismatch:{rv.label}={rv.raw_text}")
            if rv.entity and not _text_contains_verbatim(corpus, rv.entity):
                checks["constraint_and_context_alignment"] = False
                failures.append(f"entity_mismatch:{rv.entity}_not_in_{cid_str}")
            if rv.period and not _text_contains_verbatim(corpus, rv.period):
                checks["constraint_and_context_alignment"] = False
                failures.append(f"period_mismatch:{rv.period}_not_in_{cid_str}")

        # 3. Constraint exclusion check (no cited chunk from an excluded attachment)
        excluded_pdfs: set[str] = set()
        if resolution is not None:
            for c in resolution.active_constraints:
                for term in c.excluded_terms:
                    for pdf_m in re.findall(r"[A-Za-z0-9._-]+\.pdf", term.lower()):
                        excluded_pdfs.add(pdf_m)
        for cid_str, r in db_chunks.items():
            att = str(r.get("attachment_filename") or "").lower()
            if not att and isinstance(r.get("metadata_json"), dict):
                att = str(r["metadata_json"].get("attachment_filename") or "").lower()
            if att and att in excluded_pdfs:
                checks["constraint_and_context_alignment"] = False
                failures.append(f"cited_excluded_attachment:{att}:{cid_str}")

        # 4. AST Decimal math recomputation & operand fidelity
        if candidate.calculation_plan is not None:
            all_cited_corpus = "\n".join(_chunk_corpus(cid_str) for cid_str in db_chunks)
            for op in candidate.calculation_plan.operands:
                if op.source_chunk_id is not None:
                    op_cid = str(op.source_chunk_id)
                    if op_cid not in db_chunks:
                        checks["verbatim_value_fidelity"] = False
                        failures.append(f"operand_missing_chunk:{op.name}:{op_cid}")
                    elif not _text_contains_verbatim(_chunk_corpus(op_cid), op.raw_text):
                        checks["verbatim_value_fidelity"] = False
                        failures.append(f"operand_not_verbatim:{op.name}={op.raw_text}")
                else:
                    if not _text_contains_verbatim(all_cited_corpus, op.raw_text):
                        checks["verbatim_value_fidelity"] = False
                        failures.append(f"operand_not_in_cited_chunks:{op.name}={op.raw_text}")

            try:
                calc_result = execute_calculation_plan(candidate.calculation_plan)
            except CalculationError as exc:
                checks["ast_math_recomputation"] = False
                failures.append(f"ast_math_failed:{exc}")

        passed = len(failures) == 0 and all(checks.values())
        status: Literal["VERIFIED", "UNSUPPORTED"] = "VERIFIED" if passed else "UNSUPPORTED"
        final_answer_text = candidate.answer_text
        if not passed and not final_answer_text.upper().startswith("UNSUPPORTED"):
            final_answer_text = f"UNSUPPORTED ({'; '.join(failures)}): {candidate.answer_text}"

        return self._build_result(
            candidate=candidate,
            thread_id=thread_id,
            source_id=source_id,
            origin=origin,
            status=status,
            answer_text=final_answer_text,
            calc_result=calc_result,
            checks=checks,
            failures=failures,
        )

    @staticmethod
    def _build_result(
        *,
        candidate: CandidateAnswer,
        thread_id: UUID | None,
        source_id: UUID | None,
        origin: Literal["email_extracted", "ad_hoc"],
        status: Literal["VERIFIED", "UNSUPPORTED"],
        answer_text: str,
        calc_result: CalculationResult | None,
        checks: dict[str, bool],
        failures: list[str],
    ) -> VerifiedAnswer:
        return VerifiedAnswer(
            thread_id=thread_id,
            source_id=source_id,
            question_text=candidate.question_text,
            origin=origin,
            status=status,
            answer_text=answer_text,
            reported_values=candidate.reported_values,
            calculation_plan=candidate.calculation_plan,
            calculated_result=calc_result,
            cited_chunk_ids=candidate.cited_chunk_ids,
            verifier_checks=VerifierCheckResult(
                passed=(status == "VERIFIED"),
                checks=checks,
                failure_reasons=failures,
            ),
        )


def persist_answer(conn: psycopg.Connection, answer: VerifiedAnswer) -> UUID:
    """Persist a VERIFIED or UNSUPPORTED answer into the answers table."""
    conn.execute(
        """
        INSERT INTO answers (
            answer_id, thread_id, source_id, question_text, origin, status,
            answer_text, reported_values_json, calculation_plan_json,
            calculated_result_json, cited_chunk_ids, verifier_checks_json
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)
        """,
        (
            str(answer.answer_id),
            str(answer.thread_id) if answer.thread_id else None,
            str(answer.source_id) if answer.source_id else None,
            answer.question_text,
            answer.origin,
            answer.status,
            answer.answer_text,
            json.dumps([rv.model_dump(mode="json") for rv in answer.reported_values]),
            json.dumps(answer.calculation_plan.model_dump(mode="json")) if answer.calculation_plan else None,
            json.dumps(answer.calculated_result.model_dump(mode="json")) if answer.calculated_result else None,
            json.dumps([str(cid) for cid in answer.cited_chunk_ids]),
            json.dumps(answer.verifier_checks.model_dump(mode="json")),
        ),
    )
    return answer.answer_id


_QA_PROMPT = (
    "Answer the question strictly from the provided retrieved chunks, parent tables, footnotes, "
    "and active thread constraints. Do NOT invent or extrapolate numbers. "
    "Output strict JSON matching CandidateAnswer: "
    "{'question_text': str, 'answer_text': str, 'is_supported': bool, "
    "'reported_values': [{'label': str, 'raw_text': str, 'unit': str|null, "
    "'entity': str|null, 'period': str|null, 'chunk_id': uuid}], "
    "'calculation_plan': {'expression': str, 'operands': [{'name': str, 'reported_value': str, "
    "'raw_text': str, 'unit': str|null, 'source_chunk_id': uuid}], "
    "'expected_unit': str|null, 'operation_kind': 'arithmetic|percentage|ratio|custom', "
    "'precision': int|null} | null, "
    "'cited_chunk_ids': [uuid]}. "
    "If evidence is missing or conflicting, set is_supported=false and cited_chunk_ids=[]."
)

_QUESTION_STOPWORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "are", "was", "were", "been", "have", "has", "had", "does", "did", "will",
    "would", "could", "should", "is", "in", "on", "of", "to", "a", "an", "by",
    "per", "all", "total", "please", "verify", "calculate", "compute", "confirm",
    "find", "report", "tell", "give", "much", "many",
}
_MONEY_VAL_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")


def _strip_question_sentences(text: str) -> str:
    """Remove interrogative sentences and email metadata headers so questions never self-cite as evidence."""
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[Email #"):
            continue
        sents = re.split(r"(?<=[.?!])\s+", line)
        non_q = [s for s in sents if s.strip() and not s.strip().endswith("?")]
        if non_q:
            kept_lines.append(" ".join(non_q))
    return "\n".join(kept_lines)


def _deterministic_synthesize(
    question_text: str,
    retrieval: RetrievalResult,
) -> CandidateAnswer:
    """General-purpose extractive synthesis fallback when AI synthesis is offline/unconfigured."""
    if not retrieval.chunks:
        return CandidateAnswer(
            question_text=question_text,
            answer_text="Insufficient evidence in the email thread or attached PDFs.",
            is_supported=False,
            cited_chunk_ids=[],
        )

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9._-]{1,}", question_text.lower())
        if tok not in _QUESTION_STOPWORDS
    }
    id_or_year_tokens = {
        t.lower()
        for t in re.findall(r"\b[A-Z]{2,}-\d[\w-]*\b|\b\d{4}\b", question_text)
    }
    named_entities = {
        w.lower()
        for w in re.findall(r"(?<!^)(?<!\.\s)\b[A-Z][a-z]{2,}\b", question_text)
        if w.lower() not in _QUESTION_STOPWORDS
    }

    # Score retrieved chunks by keyword/exact overlap against non-question evidence
    best_chunks = []
    for ch in retrieval.chunks:
        base_text = (
            _strip_question_sentences(ch.content_text)
            if ch.chunk_type == "email_message"
            else ch.content_text
        )
        corpus = base_text.lower()
        if ch.parent_table is not None:
            corpus += " " + ch.parent_table.markdown_text.lower()
        token_hits = sum(1 for tok in q_tokens if tok in corpus)
        exact_boost = 2 if ("exact" in ch.matched_signals and token_hits > 0) else 0
        best_chunks.append((token_hits, token_hits + exact_boost, ch.rerank_score, base_text, corpus, ch))

    best_chunks.sort(key=lambda item: (item[1], item[2]), reverse=True)
    top_tok_hits, _, _, _, _, top_chunk = best_chunks[0]

    # Combine top matching evidence to verify coverage of key entities/identifiers
    positive_chunks = [item for item in best_chunks[:2] if item[0] > 0]
    combined_corpus = " ".join(item[4] for item in positive_chunks)
    combined_hits = sum(1 for tok in q_tokens if tok in combined_corpus)
    min_required_hits = 1 if len(q_tokens) <= 1 else max(2, int(len(q_tokens) * 0.45 + 0.5))

    missing_ids = any(tok not in combined_corpus for tok in id_or_year_tokens)
    missing_entities = bool(named_entities) and not any(ent in combined_corpus for ent in named_entities)

    if q_tokens and (top_tok_hits == 0 or combined_hits < min_required_hits or missing_ids or missing_entities):
        return CandidateAnswer(
            question_text=question_text,
            answer_text="No evidence in the email thread or attached PDFs matches the requested topic.",
            is_supported=False,
            cited_chunk_ids=[],
        )

    # Extract concise matching line(s) and verbatim reported values
    cited_ids = [item[5].chunk_id for item in positive_chunks] or [top_chunk.chunk_id]
    evidence_lines: list[str] = []
    reported_values: list[ReportedValue] = []

    for cid in cited_ids:
        chunk_obj = next(c for c in retrieval.chunks if c.chunk_id == cid)
        raw_ev_text = (
            _strip_question_sentences(chunk_obj.content_text)
            if chunk_obj.chunk_type == "email_message"
            else chunk_obj.content_text
        )
        lines = [ln.strip() for ln in raw_ev_text.splitlines() if ln.strip() and not ln.startswith("[Section:")]
        matching_lines = [
            ln for ln in lines
            if any(tok in ln.lower() for tok in q_tokens)
        ] or lines[:2]
        snippet = " | ".join(matching_lines[:2])
        evidence_lines.append(snippet)

        for m in _MONEY_VAL_RE.finditer(snippet):
            raw_num = m.group(0)
            if not re.search(r"\d", raw_num):
                continue
            unit = "USD" if "$" in raw_num else ("%" if "%" in raw_num else None)
            if unit or "." in raw_num or "," in raw_num:
                reported_values.append(
                    ReportedValue(
                        label=f"value_{len(reported_values) + 1}",
                        raw_text=raw_num,
                        unit=unit,
                        chunk_id=cid,
                    )
                )

    answer_text = " ".join(evidence_lines).strip()
    return CandidateAnswer(
        question_text=question_text,
        answer_text=answer_text,
        is_supported=True,
        reported_values=reported_values[:5],
        calculation_plan=None,
        cited_chunk_ids=cited_ids,
    )


class QAPipeline:
    """End-to-end Step 4 QA orchestrator: ThreadResolver -> HybridRetriever -> Synthesis -> AnswerVerifier -> DB."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        *,
        thread_resolver: ThreadResolver | None = None,
        retriever: HybridRetriever | None = None,
        verifier: AnswerVerifier | None = None,
        http_client: httpx.Client | None = None,
        synthesizer: Callable[[str, RetrievalResult, ThreadResolution], CandidateAnswer] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self.thread_resolver = thread_resolver or ThreadResolver(
            settings=self.settings, telemetry=self.telemetry, http_client=http_client
        )
        self.retriever = retriever or HybridRetriever(
            settings=self.settings, telemetry=self.telemetry
        )
        self.verifier = verifier or AnswerVerifier()
        self._http_client = http_client
        self._custom_synthesizer = synthesizer

    def answer_question(
        self,
        conn: psycopg.Connection,
        question_text: str,
        *,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        origin: Literal["email_extracted", "ad_hoc"] = "ad_hoc",
        resolution: ThreadResolution | None = None,
        persist: bool = True,
    ) -> VerifiedAnswer:
        """Answer a single question with cached thread resolution, hybrid retrieval, and deterministic verification."""
        resolved_tid = thread_id
        if resolved_tid is None and source_id is not None:
            row = conn.execute(
                "SELECT thread_id FROM sources WHERE source_id = %s",
                (str(source_id),),
            ).fetchone()
            if row and row["thread_id"]:
                resolved_tid = UUID(str(row["thread_id"]))

        # 1. Resolve thread once (cached in email_messages.parsed_directives_json)
        res = resolution or self.thread_resolver.resolve_thread(
            conn, thread_id=resolved_tid, source_id=source_id
        )

        # 2. Hybrid retrieval filtered by active constraints + parent table/footnote expansion
        retrieval = self.retriever.retrieve(
            conn,
            question_text,
            thread_id=resolved_tid or res.thread_id,
            source_id=source_id,
            active_constraints=res.active_constraints,
        )

        # 3. Synthesize CandidateAnswer (custom hook -> AI -> deterministic extractive fallback)
        candidate = self._synthesize(
            question_text,
            retrieval,
            res,
            source_id=source_id,
            conn=conn,
        )

        # 4. Deterministic-only verification (ZERO AI verification calls!)
        verified = self.verifier.verify(
            conn,
            candidate,
            thread_id=resolved_tid or res.thread_id,
            source_id=source_id,
            resolution=res,
            origin=origin,
        )

        if persist and (source_id is not None or resolved_tid is not None):
            persist_answer(conn, verified)

        return verified

    def answer_all_email_questions(
        self,
        conn: psycopg.Connection,
        *,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        persist: bool = True,
    ) -> list[VerifiedAnswer]:
        """Resolve thread once and answer every extracted email question."""
        res = self.thread_resolver.resolve_thread(
            conn, thread_id=thread_id, source_id=source_id
        )
        answers: list[VerifiedAnswer] = []
        for eq in res.extracted_questions:
            ans = self.answer_question(
                conn,
                eq.question_text,
                thread_id=res.thread_id or thread_id,
                source_id=source_id,
                origin="email_extracted",
                resolution=res,
                persist=persist,
            )
            answers.append(ans)
        return answers

    def _synthesize(
        self,
        question_text: str,
        retrieval: RetrievalResult,
        resolution: ThreadResolution,
        *,
        source_id: UUID | None,
        conn: psycopg.Connection,
    ) -> CandidateAnswer:
        if self._custom_synthesizer is not None:
            return self._custom_synthesizer(question_text, retrieval, resolution)

        if not retrieval.chunks:
            return _deterministic_synthesize(question_text, retrieval)

        use_gemini = bool(not self.settings.local_only and self.settings.gemini_api_key.strip())
        if use_gemini:
            ai_cand = self._try_ai_synthesize(
                question_text,
                retrieval,
                resolution,
                provider="gemini",
                model=self.settings.gemini_model,
                source_id=source_id,
                conn=conn,
            )
            if ai_cand is not None:
                return ai_cand

        if self.settings.local_only or self._http_client is not None:
            ai_cand = self._try_ai_synthesize(
                question_text,
                retrieval,
                resolution,
                provider="ollama",
                model=self.settings.ollama_vision_model,
                source_id=source_id,
                conn=conn,
            )
            if ai_cand is not None:
                return ai_cand

        return _deterministic_synthesize(question_text, retrieval)

    def _try_ai_synthesize(
        self,
        question_text: str,
        retrieval: RetrievalResult,
        resolution: ThreadResolution,
        *,
        provider: Literal["gemini", "ollama"],
        model: str,
        source_id: UUID | None,
        conn: psycopg.Connection,
    ) -> CandidateAnswer | None:
        context_payload = {
            "question": question_text,
            "active_constraints": [c.model_dump(mode="json") for c in resolution.active_constraints],
            "ambiguities": [a.model_dump(mode="json") for a in resolution.ambiguities],
            "chunks": [
                {
                    "chunk_id": str(c.chunk_id),
                    "chunk_type": c.chunk_type,
                    "attachment_filename": c.attachment_filename,
                    "physical_page_num": c.physical_page_num,
                    "content_text": c.content_text,
                }
                for c in retrieval.chunks
            ],
            "parent_tables": [t.model_dump(mode="json") for t in retrieval.parent_tables],
            "footnotes": [f.model_dump(mode="json") for f in retrieval.footnotes],
        }
        prompt_text = f"{_QA_PROMPT}\n\nCONTEXT:\n{json.dumps(context_payload)}"
        max_attempts = 1 + self.settings.vision_max_retries

        for attempt in range(max_attempts):
            timer = StageTimer()
            in_tok = 0
            out_tok = 0
            finish_reason = "stop"
            try:
                with timer:
                    if provider == "gemini":
                        raw_json, in_tok, out_tok, finish_reason = self._call_gemini(prompt_text, model=model)
                    else:
                        raw_json, in_tok, out_tok, finish_reason = self._call_ollama(prompt_text, model=model)

                if self.telemetry is not None:
                    self.telemetry.log_call(
                        stage="qa_synthesis",
                        provider=provider,
                        model=model,
                        source_id=source_id,
                        call_count=1,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_ms=timer.latency_ms,
                        conn=conn,
                    )

                if finish_reason.lower() in {"length", "max_tokens"}:
                    raise ValueError(f"Truncated QA output: {finish_reason}")

                return CandidateAnswer.model_validate(raw_json)
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, ValueError):
                if attempt + 1 >= max_attempts:
                    return None
        return None

    def _call_gemini(self, prompt_text: str, *, model: str) -> tuple[dict[str, Any], int, int, str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={self.settings.gemini_api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json",
            },
        }
        client = self._http_client or httpx.Client(timeout=45.0)
        close_client = self._http_client is None
        try:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if close_client:
                client.close()

        cand = (data.get("candidates") or [{}])[0]
        finish_reason = str(cand.get("finishReason") or "STOP")
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        usage = data.get("usageMetadata") or {}
        return (
            json.loads(text),
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
            finish_reason,
        )

    def _call_ollama(self, prompt_text: str, *, model: str) -> tuple[dict[str, Any], int, int, str]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        body = {
            "model": model,
            "stream": False,
            "format": CandidateAnswer.model_json_schema(),
            "options": {"temperature": 0.0},
            "messages": [{"role": "user", "content": prompt_text}],
        }
        client = self._http_client or httpx.Client(timeout=60.0)
        close_client = self._http_client is None
        try:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if close_client:
                client.close()

        content = str((data.get("message") or {}).get("content") or "").strip()
        return (
            json.loads(content),
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
            str(data.get("done_reason") or "stop"),
        )
