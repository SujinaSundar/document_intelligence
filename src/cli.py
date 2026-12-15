"""Step 5: Typer CLI (`ingest`, `answer-email`, `ask`, `verify-readback`, `evaluate`)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import typer

from src.config import get_settings
from src.db.connection import apply_schema, close_pools, get_connection, pooled_connection
from src.db.repository import (
    get_thread_sources,
    ingest_eml_payloads,
    retry_needs_review_pages,
    verify_readback,
)
from src.evaluate import EvalCase, run_benchmark_from_files
from src.jobs.queue import JobQueue
from src.qa.retriever import HybridRetriever
from src.qa.verifier import QAPipeline
from src.telemetry import TelemetryLogger
from src.worker import JobWorker

app = typer.Typer(
    name="email-intel",
    help="Autonomous Email-to-Answer PDF Intelligence Subsystem CLI",
    no_args_is_help=True,
)


@app.command("ingest")
def cmd_ingest(
    eml_files: list[Path] = typer.Argument(..., exists=True, readable=True, help="One or more .eml files"),
) -> None:
    """Ingest .eml file(s) through R01-R05 and resolve chronological directives once."""
    cfg = get_settings()
    apply_schema(settings=cfg)
    payloads = [(p.name, p.read_bytes()) for p in eml_files]

    with get_connection(cfg) as conn:
        summary = ingest_eml_payloads(conn, payloads, settings=cfg)
        conn.commit()

    typer.echo(summary.model_dump_json(indent=2))


@app.command("answer-email")
def cmd_answer_email(
    thread_id: UUID = typer.Argument(..., help="Target thread UUID"),
    out: Path = typer.Option(Path("answers.json"), "--out", "-o", help="Export JSON path"),
    use_reranker: bool = typer.Option(True, "--reranker/--no-reranker", help="Enable BAAI/bge-reranker-base"),
) -> None:
    """Answer all extracted questions from an email thread and export answers.json."""
    cfg = get_settings()
    with get_connection(cfg) as conn:
        sources = get_thread_sources(conn, thread_id)
        primary_sid = next(
            (UUID(str(s["source_id"])) for s in sources if s["status"] != "quarantined"),
            None,
        )
        tel = TelemetryLogger(conn=conn)
        retriever = HybridRetriever(settings=cfg, telemetry=tel, use_reranker=use_reranker)
        qa = QAPipeline(settings=cfg, telemetry=tel, retriever=retriever)
        answers = qa.answer_all_email_questions(conn, thread_id=thread_id, source_id=primary_sid)
        conn.commit()

    payload = [a.model_dump(mode="json") for a in answers]
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for a in answers:
        typer.echo(f"[{a.status}] {a.question_text} -> {a.answer_text}")
    typer.echo(f"Exported {len(answers)} answer(s) to {out}")


@app.command("ask")
def cmd_ask(
    thread_id: UUID = typer.Argument(..., help="Target thread UUID"),
    question: str = typer.Argument(..., help="Ad-hoc question"),
    use_reranker: bool = typer.Option(True, "--reranker/--no-reranker", help="Enable BAAI/bge-reranker-base"),
) -> None:
    """Answer an ad-hoc question against an ingested thread with deterministic verification."""
    cfg = get_settings()
    with get_connection(cfg) as conn:
        sources = get_thread_sources(conn, thread_id)
        primary_sid = next(
            (UUID(str(s["source_id"])) for s in sources if s["status"] != "quarantined"),
            None,
        )
        tel = TelemetryLogger(conn=conn)
        retriever = HybridRetriever(settings=cfg, telemetry=tel, use_reranker=use_reranker)
        qa = QAPipeline(settings=cfg, telemetry=tel, retriever=retriever)
        ans = qa.answer_question(
            conn,
            question,
            thread_id=thread_id,
            source_id=primary_sid,
            origin="ad_hoc",
        )
        conn.commit()

    typer.echo(ans.model_dump_json(indent=2))


@app.command("verify-readback")
def cmd_verify_readback(
    thread_id: UUID = typer.Argument(..., help="Target thread UUID"),
) -> None:
    """Verify on-disk SHA-256, page_manifest count, and stored vs. indexed chunk-ID parity."""
    cfg = get_settings()
    with get_connection(cfg) as conn:
        report = verify_readback(conn, thread_id)
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("evaluate")
def cmd_evaluate(
    eml_files: list[Path] = typer.Option(
        [Path("tests/fixtures/unseen_procurement_thread.eml")],
        "--eml",
        exists=True,
        readable=True,
        help=".eml file(s) to benchmark",
    ),
    cases_json: Path = typer.Option(
        Path("tests/fixtures/unseen_benchmark_cases.json"),
        "--cases",
        exists=True,
        readable=True,
        help="JSON list of EvalCase objects",
    ),
    out: Path | None = typer.Option(None, "--out", "-o", help="Optional output report JSON path"),
) -> None:
    """Run Section 7 completeness, IR P/R/F1, exact-field accuracy, A01-A05, and reranker ablation."""
    raw_cases = json.loads(cases_json.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw_cases]
    report = run_benchmark_from_files(eml_files, cases)
    rendered = report.model_dump_json(indent=2)
    if out is not None:
        out.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)


@app.command("retry-needs-review")
def cmd_retry_needs_review(
    source_id: UUID = typer.Argument(..., help="Target source UUID"),
    pdf_path: Path | None = typer.Option(
        None,
        "--pdf-path",
        exists=True,
        readable=True,
        help="Optional PDF path override if raw_bytes_path moved",
    ),
    delay_seconds: float = typer.Option(
        4.0,
        "--delay-seconds",
        min=0.0,
        help="Delay in seconds between Vision LLM API calls",
    ),
    recheck_anomalies: bool = typer.Option(
        False,
        "--recheck-anomalies",
        help="Scan already-extracted pages for chart/degenerate-table anomalies and escalate them to Vision LLM",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report flagged physical_page_num list and anomaly reasons without modifying DB or calling Vision LLM",
    ),
) -> None:
    """Retry status='needs_review' pages (or --recheck-anomalies) via Vision LLM and re-index recovered pages."""
    cfg = get_settings()
    with get_connection(cfg) as conn:
        report = retry_needs_review_pages(
            conn,
            source_id,
            pdf_path=pdf_path,
            delay_seconds=delay_seconds,
            recheck_anomalies=recheck_anomalies,
            dry_run=dry_run,
            settings=cfg,
        )
        if not dry_run:
            conn.commit()

    typer.echo(report.model_dump_json(indent=2))


@app.command("worker")
def cmd_worker(
    once: bool = typer.Option(False, "--once", help="Process at most one ready job and exit"),
) -> None:
    """Run the PostgreSQL-backed durable async job worker."""
    cfg = get_settings()
    apply_schema(settings=cfg)
    worker = JobWorker(settings=cfg)
    try:
        if once:
            job = worker.process_one()
            typer.echo(job.model_dump_json(indent=2) if job else json.dumps({"processed": None}))
        else:
            worker.run_forever()
    finally:
        close_pools()


@app.command("job-status")
def cmd_job_status(
    job_id: UUID = typer.Argument(..., help="Target job UUID"),
) -> None:
    """Print durable job status and per-page checkpoint progress."""
    cfg = get_settings()
    with pooled_connection(cfg) as conn:
        job = JobQueue(cfg).get_job(conn, job_id)
    typer.echo(job.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
