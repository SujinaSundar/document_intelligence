"""Step 4: Generic UTC-ordered email thread resolver cached in email_messages.parsed_directives_json."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal
from uuid import UUID

import httpx
import psycopg
from pydantic import BaseModel, Field, ValidationError

from src.config import Settings, get_settings
from src.llm_utils import post_gemini_generate_json
from src.security import PROMPT_INJECTION_GUARD_NOTICE, wrap_untrusted_evidence
from src.telemetry import StageTimer, TelemetryLogger

logger = logging.getLogger(__name__)


class ActiveConstraint(BaseModel):
    """Active instruction or scope constraint effective after chronological UTC resolution."""

    constraint_id: str
    scope: str = "global"
    rule_text: str
    source_message_seq: int
    source_rfc_message_id: str | None = None
    sent_at_utc: str | None = None
    excluded_terms: list[str] = Field(default_factory=list)
    preferred_terms: list[str] = Field(default_factory=list)
    target_attachment: str | None = None


class SupersededInstruction(BaseModel):
    """Earlier email directive overridden by a later UTC message."""

    earlier_seq: int
    earlier_text: str
    superseded_by_seq: int
    reason: str


class ThreadFact(BaseModel):
    """Explicit factual assertion stated in the email thread itself."""

    fact_text: str
    source_message_seq: int
    sent_at_utc: str | None = None


class Ambiguity(BaseModel):
    """Unresolved conflict or ambiguity flagged rather than guessed."""

    description: str
    conflicting_messages: list[int] = Field(default_factory=list)
    needs_clarification: bool = True


class ExtractedQuestion(BaseModel):
    """Actionable question found in the email thread."""

    question_text: str
    source_message_seq: int
    requires_calculation: bool = False


class ThreadResolution(BaseModel):
    """Complete chronological thread analysis cached per thread."""

    thread_id: UUID | None = None
    active_constraints: list[ActiveConstraint] = Field(default_factory=list)
    superseded_instructions: list[SupersededInstruction] = Field(default_factory=list)
    thread_facts: list[ThreadFact] = Field(default_factory=list)
    ambiguities: list[Ambiguity] = Field(default_factory=list)
    extracted_questions: list[ExtractedQuestion] = Field(default_factory=list)
    resolution_mode: Literal["gemini", "ollama", "deterministic_fallback"] = "deterministic_fallback"
    from_cache: bool = False


_THREAD_PROMPT = (
    "Analyze this chronologically ordered email thread (1 = earliest UTC, N = latest UTC). "
    "Later UTC messages ALWAYS override conflicting earlier instructions. "
    "Extract strict JSON matching the schema: "
    "{'active_constraints': [{'constraint_id': str, 'scope': str, 'rule_text': str, "
    "'source_message_seq': int, 'source_rfc_message_id': str|null, 'sent_at_utc': str|null, "
    "'excluded_terms': [str], 'preferred_terms': [str], 'target_attachment': str|null}], "
    "'superseded_instructions': [{'earlier_seq': int, 'earlier_text': str, 'superseded_by_seq': int, 'reason': str}], "
    "'thread_facts': [{'fact_text': str, 'source_message_seq': int, 'sent_at_utc': str|null}], "
    "'ambiguities': [{'description': str, 'conflicting_messages': [int], 'needs_clarification': true}], "
    "'extracted_questions': [{'question_text': str, 'source_message_seq': int, 'requires_calculation': bool}]}. "
    "Flag unresolved contradictions as ambiguities instead of guessing."
)

_OVERRIDE_CUE_RE = re.compile(
    r"\b(?:ignore|disregard|supersede|superseded|override|overridden|replace|replaced\s+by|"
    r"instead\s+of|do\s+not\s+use|don't\s+use|cancel|void|exclude|revised|use\s+.+?\s+only)\b",
    re.IGNORECASE,
)
_DIRECTIVE_CUE_RE = re.compile(
    r"\b(?:must|should|only|use|apply|exclude|ignore|limit|cap|capped|prioritize|assume|"
    r"filter|scope|effective|deadline|currency|tier)\b",
    re.IGNORECASE,
)
_AMBIGUITY_CUE_RE = re.compile(
    r"\b(?:ambiguous|unclear|tbd|to\s+be\s+confirmed|pending\s+confirmation|"
    r"either\s+.+?\s+or\s+|not\s+sure\s+whether|clarify\s+whether)\b",
    re.IGNORECASE,
)
_CALC_CUE_RE = re.compile(
    r"\b(?:total|sum|difference|variance|delta|ratio|percent|percentage|average|mean|"
    r"how\s+much|how\s+many|calculate|compute|net|subtotal|tax|discount|margin|growth)\b",
    re.IGNORECASE,
)
_QUOTED_OR_PDF_REF_RE = re.compile(
    r"([A-Za-z0-9._-]+\.pdf)\b|\"([^\"]+)\"|'([^']+)'",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.?!])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _extract_excluded_and_preferred(sentence: str) -> tuple[list[str], list[str], str | None]:
    excluded: list[str] = []
    preferred: list[str] = []
    target_pdf: str | None = None

    # Allow internal dots in filenames (e.g. draft_v1.pdf) and decimals, stopping only at ';', ',', or sentence end.
    m_ignore = re.search(
        r"\b(?:ignore|disregard|exclude|do\s+not\s+use|don't\s+use|supersede[sd]?)\s+([^;,\n]+?)(?:[;,]|\.\s*$|$)",
        sentence,
        re.IGNORECASE,
    )
    if m_ignore:
        phrase = m_ignore.group(1).strip().rstrip(".")
        # Trim trailing "and use ..."
        phrase = re.split(r"\b(?:and\s+use|instead|in\s+favor\s+of)\b", phrase, maxsplit=1, flags=re.IGNORECASE)[0].strip().rstrip(".")
        if phrase:
            excluded.append(phrase)

    m_use = re.search(
        r"\b(?:use|apply|switch\s+to|replaced\s+by)\s+([^;,\n]+?)(?:\s+only)?(?:[;,]|\.\s*$|$)",
        sentence,
        re.IGNORECASE,
    )
    if m_use:
        pref = re.sub(r"\s+only$", "", m_use.group(1).strip().rstrip("."), flags=re.IGNORECASE).strip()
        if pref and not any(pref.lower() == ex.lower() for ex in excluded):
            preferred.append(pref)

    for m in _QUOTED_OR_PDF_REF_RE.finditer(sentence):
        pdf_ref = m.group(1)
        if pdf_ref and not any(pdf_ref.lower() in ex.lower() for ex in excluded):
            target_pdf = pdf_ref
    return excluded, preferred, target_pdf


def _deterministic_resolve(
    messages: list[dict[str, Any]],
    thread_id: UUID | None,
) -> ThreadResolution:
    """General-purpose chronological UTC thread parser when AI providers are unavailable."""
    active_constraints: list[ActiveConstraint] = []
    superseded: list[SupersededInstruction] = []
    thread_facts: list[ThreadFact] = []
    ambiguities: list[Ambiguity] = []
    questions: list[ExtractedQuestion] = []

    seen_q: set[str] = set()
    earlier_directives: list[tuple[int, str, set[str]]] = []

    for msg in messages:
        seq = int(msg.get("sequence_num") or 1)
        rfc_id = msg.get("rfc_message_id")
        sent_raw = msg.get("sent_at_utc")
        sent_str = sent_raw.isoformat() if hasattr(sent_raw, "isoformat") else (str(sent_raw) if sent_raw else None)
        body = str(msg.get("body_text") or "")

        for sent in _split_sentences(body):
            # 1. Extract questions (ending with '?' or explicit action requests)
            if sent.endswith("?"):
                q_norm = sent.lower()
                if q_norm not in seen_q:
                    seen_q.add(q_norm)
                    questions.append(
                        ExtractedQuestion(
                            question_text=sent,
                            source_message_seq=seq,
                            requires_calculation=bool(_CALC_CUE_RE.search(sent)),
                        )
                    )
            elif re.match(
                r"^(?:please\s+)?(?:verify|calculate|compute|confirm|determine|find|list|report)\b",
                sent,
                re.IGNORECASE,
            ):
                q_norm = sent.lower()
                if q_norm not in seen_q:
                    seen_q.add(q_norm)
                    questions.append(
                        ExtractedQuestion(
                            question_text=sent,
                            source_message_seq=seq,
                            requires_calculation=bool(_CALC_CUE_RE.search(sent)),
                        )
                    )

            # 2. Ambiguities
            if _AMBIGUITY_CUE_RE.search(sent):
                ambiguities.append(
                    Ambiguity(
                        description=sent,
                        conflicting_messages=[seq],
                        needs_clarification=True,
                    )
                )

            # 3. Override / directive detection
            is_override = bool(_OVERRIDE_CUE_RE.search(sent))
            is_directive = is_override or bool(_DIRECTIVE_CUE_RE.search(sent))
            if is_directive and not sent.endswith("?"):
                excluded, preferred, target_pdf = _extract_excluded_and_preferred(sent)
                tokens = set(re.findall(r"[a-z0-9._-]{3,}", sent.lower()))

                if is_override and earlier_directives:
                    # Mark matching earlier directives as superseded and remove from active_constraints
                    matched_seqs: set[int] = set()
                    ex_tokens = {
                        tok
                        for ex in excluded
                        for tok in re.findall(r"[a-z0-9._-]{3,}", ex.lower())
                        if tok not in {"the", "and", "for", "from", "all", "this", "that"}
                    }
                    for prev_seq, prev_text, prev_tokens in earlier_directives:
                        if prev_seq >= seq:
                            continue
                        overlap = (ex_tokens & prev_tokens) if ex_tokens else (tokens & prev_tokens)
                        if len(overlap) >= 1 or (
                            not ex_tokens and any(k in prev_text.lower() for k in ("use", "standard", "draft", "rate", "tier", "v1"))
                        ):
                            matched_seqs.add(prev_seq)
                            superseded.append(
                                SupersededInstruction(
                                    earlier_seq=prev_seq,
                                    earlier_text=prev_text,
                                    superseded_by_seq=seq,
                                    reason=sent,
                                )
                            )
                    if matched_seqs:
                        active_constraints = [
                            c for c in active_constraints if c.source_message_seq not in matched_seqs
                        ]

                constraint = ActiveConstraint(
                    constraint_id=f"c_{seq}_{len(active_constraints) + 1}",
                    scope="attachment" if target_pdf else "global",
                    rule_text=sent,
                    source_message_seq=seq,
                    source_rfc_message_id=rfc_id,
                    sent_at_utc=sent_str,
                    excluded_terms=excluded,
                    preferred_terms=preferred,
                    target_attachment=target_pdf,
                )
                active_constraints.append(constraint)
                earlier_directives.append((seq, sent, tokens))
            elif not sent.endswith("?") and len(sent) >= 15:
                thread_facts.append(
                    ThreadFact(
                        fact_text=sent,
                        source_message_seq=seq,
                        sent_at_utc=sent_str,
                    )
                )

    # Detect unresolved contradictions among remaining active constraints on same numeric/entity keyword
    if len(active_constraints) >= 2:
        for i in range(len(active_constraints)):
            for j in range(i + 1, len(active_constraints)):
                c1, c2 = active_constraints[i], active_constraints[j]
                if c1.sent_at_utc and c2.sent_at_utc and c1.sent_at_utc == c2.sent_at_utc:
                    # Simultaneous conflicting instructions with different numbers
                    nums1 = set(re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", c1.rule_text))
                    nums2 = set(re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", c2.rule_text))
                    if nums1 and nums2 and nums1 != nums2:
                        ambiguities.append(
                            Ambiguity(
                                description=f"Simultaneous conflicting instructions: '{c1.rule_text}' vs '{c2.rule_text}'",
                                conflicting_messages=[c1.source_message_seq, c2.source_message_seq],
                                needs_clarification=True,
                            )
                        )

    return ThreadResolution(
        thread_id=thread_id,
        active_constraints=active_constraints,
        superseded_instructions=superseded,
        thread_facts=thread_facts,
        ambiguities=ambiguities,
        extracted_questions=questions,
        resolution_mode="deterministic_fallback",
        from_cache=False,
    )


class ThreadResolver:
    """Resolves email directives, overrides, ambiguities, and questions once per thread."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self._http_client = http_client

    def resolve_thread(
        self,
        conn: psycopg.Connection,
        *,
        thread_id: UUID | None = None,
        source_id: UUID | None = None,
        force_refresh: bool = False,
    ) -> ThreadResolution:
        """Load cached parsed_directives_json or analyze the chronological thread once and cache it."""
        messages, resolved_thread_id = self._load_messages(conn, thread_id=thread_id, source_id=source_id)
        if not messages:
            return ThreadResolution(thread_id=resolved_thread_id)

        # 1. Return cached resolution if already stored in email_messages.parsed_directives_json
        if not force_refresh:
            for msg in reversed(messages):
                cached = msg.get("parsed_directives_json")
                if isinstance(cached, dict) and "active_constraints" in cached:
                    loaded = ThreadResolution.model_validate(cached)
                    return loaded.model_copy(update={"thread_id": resolved_thread_id, "from_cache": True})

        # 2. Run AI thread reasoning once (Gemini -> Ollama fallback -> deterministic fallback)
        resolution = self._run_resolution(
            messages,
            thread_id=resolved_thread_id,
            source_id=source_id,
            conn=conn,
        )

        # 3. Cache into email_messages.parsed_directives_json so we never repeat thread reasoning
        payload_json = json.dumps(resolution.model_dump(mode="json"))
        latest_msg_id = str(messages[-1]["message_id"])
        ref_json = json.dumps({"resolved_in_message_id": latest_msg_id})
        for msg in messages:
            mid = str(msg["message_id"])
            val = payload_json if mid == latest_msg_id else ref_json
            conn.execute(
                "UPDATE email_messages SET parsed_directives_json = %s::jsonb WHERE message_id = %s",
                (val, mid),
            )

        return resolution

    @staticmethod
    def _load_messages(
        conn: psycopg.Connection,
        *,
        thread_id: UUID | None,
        source_id: UUID | None,
    ) -> tuple[list[dict[str, Any]], UUID | None]:
        resolved_tid = thread_id
        if resolved_tid is None and source_id is not None:
            row = conn.execute(
                "SELECT thread_id FROM sources WHERE source_id = %s",
                (str(source_id),),
            ).fetchone()
            if row and row["thread_id"]:
                resolved_tid = UUID(str(row["thread_id"]))

        if resolved_tid is not None:
            rows = conn.execute(
                """
                SELECT message_id, thread_id, source_id, rfc_message_id, in_reply_to,
                       sender, subject, sent_at_utc, sequence_num, body_text, parsed_directives_json
                FROM email_messages
                WHERE thread_id = %s
                ORDER BY sequence_num ASC
                """,
                (str(resolved_tid),),
            ).fetchall()
            if rows:
                return rows, resolved_tid

        if source_id is not None:
            rows = conn.execute(
                """
                SELECT message_id, thread_id, source_id, rfc_message_id, in_reply_to,
                       sender, subject, sent_at_utc, sequence_num, body_text, parsed_directives_json
                FROM email_messages
                WHERE source_id = %s
                ORDER BY sequence_num ASC
                """,
                (str(source_id),),
            ).fetchall()
            return rows, resolved_tid

        return [], resolved_tid

    def _run_resolution(
        self,
        messages: list[dict[str, Any]],
        *,
        thread_id: UUID | None,
        source_id: UUID | None,
        conn: psycopg.Connection,
    ) -> ThreadResolution:
        use_gemini = bool(not self.settings.local_only and self.settings.gemini_api_key.strip())
        if use_gemini:
            ai_res = self._try_ai_resolve(
                messages,
                provider="gemini",
                model=self.settings.gemini_model,
                thread_id=thread_id,
                source_id=source_id,
                conn=conn,
            )
            if ai_res is not None:
                return ai_res

        # Try Ollama when LOCAL_ONLY=true or Gemini unavailable
        if self.settings.local_only or self._http_client is not None:
            ai_res = self._try_ai_resolve(
                messages,
                provider="ollama",
                model=self.settings.ollama_vision_model,
                thread_id=thread_id,
                source_id=source_id,
                conn=conn,
            )
            if ai_res is not None:
                return ai_res

        return _deterministic_resolve(messages, thread_id)

    def _try_ai_resolve(
        self,
        messages: list[dict[str, Any]],
        *,
        provider: Literal["gemini", "ollama"],
        model: str,
        thread_id: UUID | None,
        source_id: UUID | None,
        conn: psycopg.Connection,
    ) -> ThreadResolution | None:
        thread_text = "\n\n".join(
            f"[Message #{m.get('sequence_num')} | UTC: {m.get('sent_at_utc')} | "
            f"From: {m.get('sender')} | Subject: {m.get('subject')} | "
            f"RFC-ID: {m.get('rfc_message_id')}]\n{m.get('body_text')}"
            for m in messages
        )
        max_attempts = 1 + self.settings.vision_max_retries  # max_retries=1

        for attempt in range(max_attempts):
            timer = StageTimer()
            in_tok = 0
            out_tok = 0
            finish_reason = "stop"
            try:
                with timer:
                    if provider == "gemini":
                        raw_json, in_tok, out_tok, finish_reason = self._call_gemini(thread_text, model=model)
                    else:
                        raw_json, in_tok, out_tok, finish_reason = self._call_ollama(thread_text, model=model)

                if self.telemetry is not None:
                    self.telemetry.log_call(
                        stage="thread_resolver",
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
                    raise ValueError(f"Truncated thread_resolver output: {finish_reason}")

                parsed = ThreadResolution.model_validate(raw_json)
                return parsed.model_copy(
                    update={"thread_id": thread_id, "resolution_mode": provider, "from_cache": False}
                )
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, ValueError) as exc:
                logger.warning(
                    "thread_resolver attempt %d/%d failed via %s/%s: %s",
                    attempt + 1,
                    max_attempts,
                    provider,
                    model,
                    exc,
                )
                if attempt + 1 >= max_attempts:
                    return None
        return None

    def _call_gemini(self, thread_text: str, *, model: str) -> tuple[dict[str, Any], int, int, str]:
        guard = (
            f"{PROMPT_INJECTION_GUARD_NOTICE}\n\n"
            if self.settings.enable_prompt_injection_delimiters
            else ""
        )
        wrapped = wrap_untrusted_evidence(
            thread_text, enabled=self.settings.enable_prompt_injection_delimiters
        )
        return post_gemini_generate_json(
            api_key=self.settings.gemini_api_key,
            model=model,
            parts=[{"text": f"{_THREAD_PROMPT}\n\n{guard}THREAD:\n{wrapped}"}],
            max_output_tokens=4096,
            timeout=45.0,
            http_client=self._http_client,
        )

    def _call_ollama(self, thread_text: str, *, model: str) -> tuple[dict[str, Any], int, int, str]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        guard = (
            f"{PROMPT_INJECTION_GUARD_NOTICE}\n\n"
            if self.settings.enable_prompt_injection_delimiters
            else ""
        )
        wrapped = wrap_untrusted_evidence(
            thread_text, enabled=self.settings.enable_prompt_injection_delimiters
        )
        body = {
            "model": model,
            "stream": False,
            "format": ThreadResolution.model_json_schema(),
            "options": {
                "temperature": 0.0,
                "num_ctx": self.settings.ollama_num_ctx,
                "num_predict": self.settings.ollama_num_predict,
            },
            "messages": [{"role": "user", "content": f"{_THREAD_PROMPT}\n\n{guard}THREAD:\n{wrapped}"}],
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
