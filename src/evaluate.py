"""Step 5: Evaluation harness measuring completeness, retrieval P/R/F1, exact-field accuracy, A01-A05, reranker ablation, and telemetry."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import (
    get_thread_sources,
    ingest_eml_payloads,
    verify_readback,
)
from src.qa.retriever import (
    HybridRetriever,
    RerankerAblationReport,
    _extract_excluded_filters,
    run_reranker_ablation,
)
from src.qa.thread_resolver import ThreadResolver
from src.qa.verifier import QAPipeline
from src.telemetry import TelemetryLogger


class EvalCase(BaseModel):
    """Single labeled evaluation question (positive or A05 negative control)."""

    question_text: str
    expected_status: Literal["VERIFIED", "UNSUPPORTED"] = "VERIFIED"
    expected_substrings: list[str] = Field(default_factory=list)
    relevant_substrings: list[str] = Field(default_factory=list)
    is_negative_control: bool = False


class EvalCaseResult(BaseModel):
    """Per-question evaluation outcome."""

    question_text: str
    expected_status: str
    actual_status: str
    exact_field_match: bool
    is_negative_control: bool
    answer_text: str


class EvaluationReport(BaseModel):
    """Full Section 7 + Manager Sign-Off evaluation report."""

    thread_id: UUID
    total_pages: int
    completed_or_escalated_pages: int
    extraction_completeness_rate: float
    mean_bbox_coverage: float
    retrieval_precision: float
    retrieval_recall: float
    retrieval_f1: float
    reranker_ablation: RerankerAblationReport
    exact_field_accuracy: float
    a05_abstention_accuracy: float
    a01_a05_receipts: dict[str, bool]
    case_results: list[EvalCaseResult] = Field(default_factory=list)
    stage_telemetry: list[dict[str, Any]] = Field(default_factory=list)
    total_ai_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: int = 0
    total_cost_usd: str = "0.000000"


def _compute_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return round((2.0 * precision * recall) / (precision + recall), 4)


def _norm_match(text: str, sub: str) -> bool:
    def _canon(s: str) -> str:
        c = re.sub(r"\s+", " ", s.lower()).replace(",", "")
        c = re.sub(r"(\d)([a-z])", r"\1 \2", c)
        return c

    return _canon(sub) in _canon(text)


def evaluate_thread(
    conn: psycopg.Connection,
    thread_id: UUID,
    cases: list[EvalCase],
    *,
    settings: Settings | None = None,
    telemetry: TelemetryLogger | None = None,
    qa_pipeline: QAPipeline | None = None,
) -> EvaluationReport:
    """Evaluate extraction completeness, IR metrics + reranker ablation, exact-field accuracy, A01-A05, and telemetry."""
    cfg = settings or get_settings()
    tel = telemetry or TelemetryLogger(conn=conn)
    sources = get_thread_sources(conn, thread_id)
    source_ids = [str(s["source_id"]) for s in sources]
    primary_sid = next(
        (UUID(str(s["source_id"])) for s in sources if s["status"] != "quarantined"),
        None,
    )

    # 1. Extraction completeness from page_manifest
    manifest_rows = (
        conn.execute(
            """
            SELECT status, extracted_bbox_coverage, confidence
            FROM page_manifest
            WHERE source_id = ANY(%s::uuid[])
            """,
            (source_ids,),
        ).fetchall()
        if source_ids
        else []
    )
    total_pages = len(manifest_rows)
    ok_pages = sum(1 for r in manifest_rows if r["status"] in {"completed", "escalated"})
    completeness_rate = round(ok_pages / total_pages, 4) if total_pages else 0.0
    covs = [float(r["extracted_bbox_coverage"] or 0.0) for r in manifest_rows]
    mean_bbox_cov = round(sum(covs) / len(covs), 4) if covs else 0.0

    # 2. Thread resolution & relevant chunk mapping for IR metrics
    resolver = ThreadResolver(settings=cfg, telemetry=tel)
    resolution = resolver.resolve_thread(conn, thread_id=thread_id, source_id=primary_sid)
    excluded_pdfs, _ = _extract_excluded_filters(resolution.active_constraints)

    all_chunks = conn.execute(
        """
        SELECT c.chunk_id, c.content_text, c.metadata_json, s.attachment_filename
        FROM chunks c
        LEFT JOIN sources s ON s.source_id = c.source_id
        WHERE c.thread_id = %s
        """,
        (str(thread_id),),
    ).fetchall()

    ir_cases: list[tuple[str, set[UUID]]] = []
    for case in cases:
        if case.is_negative_control or not case.relevant_substrings:
            continue
        rel_ids: set[UUID] = set()
        for ch in all_chunks:
            att = str(ch.get("attachment_filename") or "").lower()
            if att and att in excluded_pdfs:
                continue
            txt = str(ch["content_text"] or "")
            if any(_norm_match(txt, sub) for sub in case.relevant_substrings):
                rel_ids.add(UUID(str(ch["chunk_id"])))
        if rel_ids:
            ir_cases.append((case.question_text, rel_ids))

    retriever = HybridRetriever(settings=cfg, telemetry=tel)
    ablation = run_reranker_ablation(
        retriever,
        conn,
        ir_cases,
        thread_id=thread_id,
        source_id=primary_sid,
        active_constraints=resolution.active_constraints,
        top_k=5,
    )
    precision = ablation.with_reranker.precision_at_k
    recall = ablation.with_reranker.recall_at_k
    f1 = _compute_f1(precision, recall)

    # 3. Exact-field accuracy & A05 negative-control abstention accuracy
    qa = qa_pipeline or QAPipeline(
        settings=cfg, telemetry=tel, thread_resolver=resolver, retriever=retriever
    )
    case_results: list[EvalCaseResult] = []
    pos_total = 0
    pos_correct = 0
    neg_total = 0
    neg_correct = 0

    for case in cases:
        ans = qa.answer_question(
            conn,
            case.question_text,
            thread_id=thread_id,
            source_id=primary_sid,
            origin="ad_hoc",
            resolution=resolution,
            persist=True,
        )
        combined_out = ans.answer_text
        if ans.calculated_result is not None:
            combined_out += f" {ans.calculated_result.calculated_value}"

        if case.is_negative_control or case.expected_status == "UNSUPPORTED":
            neg_total += 1
            matched = ans.status == "UNSUPPORTED"
            if matched:
                neg_correct += 1
        else:
            pos_total += 1
            matched = ans.status == "VERIFIED" and all(
                _norm_match(combined_out, sub) for sub in case.expected_substrings
            )
            if matched:
                pos_correct += 1

        case_results.append(
            EvalCaseResult(
                question_text=case.question_text,
                expected_status=case.expected_status,
                actual_status=ans.status,
                exact_field_match=matched,
                is_negative_control=case.is_negative_control,
                answer_text=ans.answer_text,
            )
        )

    exact_field_acc = round(pos_correct / pos_total, 4) if pos_total else 0.0
    a05_acc = round(neg_correct / neg_total, 4) if neg_total else 1.0

    # 4. A01-A05 verification receipts
    scan_cnt = (
        conn.execute(
            "SELECT COUNT(*) AS cnt FROM scan_receipts WHERE source_id = ANY(%s::uuid[])",
            (source_ids,),
        ).fetchone()["cnt"]
        if source_ids
        else 0
    )
    readback = verify_readback(conn, thread_id)
    verifier_ai_calls = conn.execute(
        "SELECT COUNT(*) AS cnt FROM ai_call_logs WHERE stage LIKE '%verif%'"
    ).fetchone()["cnt"]

    a01_a05 = {
        "A01_intake_and_thread_resolution": len(sources) > 0 and scan_cnt >= len(sources),
        "A02_security_gate_and_privacy": scan_cnt >= len(sources),
        "A03_extraction_completeness": total_pages > 0 and all(
            r["status"] != "pending" for r in manifest_rows
        ),
        "A04_token_safety_and_readback_parity": readback.passed and readback.max_token_count <= 420,
        "A05_abstention_and_deterministic_verifier": (a05_acc == 1.0) and (verifier_ai_calls == 0),
    }

    # 5. Stage-by-stage telemetry from ai_call_logs
    tel_rows = (
        conn.execute(
            """
            SELECT stage, provider, model,
                   SUM(call_count) AS calls,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   SUM(latency_ms) AS latency_ms,
                   SUM(estimated_cost_usd) AS cost_usd
            FROM ai_call_logs
            WHERE source_id = ANY(%s::uuid[])
            GROUP BY stage, provider, model
            ORDER BY stage, provider, model
            """,
            (source_ids,),
        ).fetchall()
        if source_ids
        else []
    )
    stage_tel = [
        {
            "stage": r["stage"],
            "provider": r["provider"],
            "model": r["model"],
            "calls": int(r["calls"] or 0),
            "input_tokens": int(r["input_tokens"] or 0),
            "output_tokens": int(r["output_tokens"] or 0),
            "latency_ms": int(r["latency_ms"] or 0),
            "estimated_cost_usd": f"{float(r['cost_usd'] or 0.0):.6f}",
        }
        for r in tel_rows
    ]

    return EvaluationReport(
        thread_id=thread_id,
        total_pages=total_pages,
        completed_or_escalated_pages=ok_pages,
        extraction_completeness_rate=completeness_rate,
        mean_bbox_coverage=mean_bbox_cov,
        retrieval_precision=precision,
        retrieval_recall=recall,
        retrieval_f1=f1,
        reranker_ablation=ablation,
        exact_field_accuracy=exact_field_acc,
        a05_abstention_accuracy=a05_acc,
        a01_a05_receipts=a01_a05,
        case_results=case_results,
        stage_telemetry=stage_tel,
        total_ai_calls=sum(s["calls"] for s in stage_tel),
        total_input_tokens=sum(s["input_tokens"] for s in stage_tel),
        total_output_tokens=sum(s["output_tokens"] for s in stage_tel),
        total_latency_ms=sum(s["latency_ms"] for s in stage_tel),
        total_cost_usd=f"{sum(float(s['estimated_cost_usd']) for s in stage_tel):.6f}",
    )


def run_benchmark_from_files(
    eml_paths: list[Path],
    cases: list[EvalCase],
    *,
    settings: Settings | None = None,
) -> EvaluationReport:
    """Ingest arbitrary .eml benchmark file(s) and execute full evaluation."""
    cfg = settings or get_settings()
    apply_schema(settings=cfg)
    payloads = [(p.name, p.read_bytes()) for p in eml_paths]

    with get_connection(cfg) as conn:
        summary = ingest_eml_payloads(conn, payloads, settings=cfg)
        report = evaluate_thread(conn, summary.thread_id, cases, settings=cfg)
        conn.commit()
        return report


def main() -> None:
    """CLI entrypoint for `python -m src.evaluate` using default synthetic unseen fixture."""
    fixture_dir = Path("tests/fixtures")
    eml_file = fixture_dir / "unseen_procurement_thread.eml"
    cases_file = fixture_dir / "unseen_benchmark_cases.json"
    if not eml_file.exists() or not cases_file.exists():
        raise SystemExit(
            "Default benchmark fixtures not found at tests/fixtures/. "
            "Use `email-intel evaluate --eml <path> --cases <json>`."
        )
    raw_cases = json.loads(cases_file.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw_cases]
    report = run_benchmark_from_files([eml_file], cases)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
