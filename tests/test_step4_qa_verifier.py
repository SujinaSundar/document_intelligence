"""Step 4 tests: ThreadResolver cache/overrides, HybridRetriever RRF+rerank+expansion, AST Decimal math, and deterministic AnswerVerifier."""

from __future__ import annotations

import json
from decimal import Decimal
from email.message import EmailMessage
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pymupdf
import pytest

from src.config import Settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import (
    create_source_record,
    index_thread,
    resolve_or_create_thread,
    update_source_record,
    upsert_thread_messages,
)
from src.extraction.page_profiler import PageProfiler
from src.extraction.router import ExtractionRouter
from src.intake.email_parser import parse_eml_bytes
from src.intake.malware_scanner import ClamAVScanner, persist_clean_attachment
from src.qa.calculator import (
    CalculationOperand,
    CalculationPlan,
    UnitMismatchError,
    UnsafeCalculationError,
    execute_calculation_plan,
)
from src.qa.retriever import HybridRetriever, run_reranker_ablation
from src.qa.thread_resolver import ThreadResolver
from src.qa.verifier import (
    AnswerVerifier,
    CandidateAnswer,
    QAPipeline,
    ReportedValue,
)
from src.telemetry import TelemetryLogger


def _build_pdf_with_table_and_footnote(
    title: str,
    intro: str,
    headers: list[str],
    rows: list[list[str]],
    footnote: str | None = None,
) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 55), title, fontsize=15)
    page.insert_textbox(pymupdf.Rect(50, 75, 560, 140), intro, fontsize=11)

    cols = [50, 190, 380, 460, 560]
    row_h = 26
    y0 = 155
    all_rows = [headers, *rows]
    shape = page.new_shape()
    for r_i in range(len(all_rows) + 1):
        y = y0 + r_i * row_h
        shape.draw_line(pymupdf.Point(cols[0], y), pymupdf.Point(cols[-1], y))
    for x in cols[: len(headers) + 1]:
        shape.draw_line(pymupdf.Point(x, y0), pymupdf.Point(x, y0 + len(all_rows) * row_h))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    for r_i, r_vals in enumerate(all_rows):
        for c_i, val in enumerate(r_vals):
            page.insert_text((cols[c_i] + 6, y0 + r_i * row_h + 18), val, fontsize=9.5)

    if footnote:
        page.insert_text((50, 680), footnote, fontsize=9.5)
    return doc.tobytes()


def test_ast_calculator_decimal_units_and_safety() -> None:
    # 1. Exact Decimal arithmetic keeping reported operands separate from calculated result
    plan = CalculationPlan(
        expression="unit_price * qty + freight",
        operands=[
            CalculationOperand(name="unit_price", reported_value="1,250.00", raw_text="$1,250.00", unit="USD"),
            CalculationOperand(name="qty", reported_value="3", raw_text="3", unit="units"),
            CalculationOperand(name="freight", reported_value="150.00", raw_text="$150.00", unit="USD"),
        ],
        expected_unit="USD",
        precision=2,
    )
    res = execute_calculation_plan(plan)
    assert res.calculated_decimal == Decimal("3900.00")
    assert res.calculated_value == "3900.00"
    assert res.unit == "USD"
    assert res.reported_operands == {"unit_price": "$1,250.00", "qty": "3", "freight": "$150.00"}

    # 2. Percentage multiplication
    pct_plan = CalculationPlan(
        expression="rate * base",
        operands=[
            CalculationOperand(name="rate", reported_value="10", raw_text="10%", unit="%"),
            CalculationOperand(name="base", reported_value="200", raw_text="$200", unit="USD"),
        ],
        expected_unit="USD",
        precision=2,
    )
    pct_res = execute_calculation_plan(pct_plan)
    assert pct_res.calculated_decimal == Decimal("20.00")
    assert pct_res.unit == "USD"

    # 3. Unit mismatch rejection (USD + EUR, USD + kg)
    bad_unit_plan = CalculationPlan(
        expression="a + b",
        operands=[
            CalculationOperand(name="a", reported_value="100", raw_text="$100", unit="USD"),
            CalculationOperand(name="b", reported_value="50", raw_text="50 EUR", unit="EUR"),
        ],
    )
    with pytest.raises(UnitMismatchError):
        execute_calculation_plan(bad_unit_plan)

    # 4. Sanitize thousands commas, equations ('= ...'), currency/unit suffixes, and spaced operand names
    lit_plan = CalculationPlan(
        expression="28,873 + (-181,784) + (-10,559)",
        operands=[],
        expected_unit="£m",
        precision=0,
    )
    lit_res = execute_calculation_plan(lit_plan)
    assert lit_res.calculated_decimal == Decimal("-163470")

    eq_unit_plan = CalculationPlan(
        expression="£28,873m + (-£181,784m) + (-10,559 £m) = -163,470 £m",
        operands=[],
        expected_unit="£m",
        precision=0,
    )
    eq_unit_res = execute_calculation_plan(eq_unit_plan)
    assert eq_unit_res.calculated_decimal == Decimal("-163470")

    named_plan = CalculationPlan(
        expression="Total assets + Total current liabilities + Total non-current liabilities",
        operands=[
            CalculationOperand(name="Total assets", reported_value="28873", raw_text="28,873", unit="£m"),
            CalculationOperand(name="Total current liabilities", reported_value="-181784", raw_text="(181,784)", unit="£m"),
            CalculationOperand(name="Total non-current liabilities", reported_value="-10559", raw_text="(10,559)", unit="£m"),
        ],
        expected_unit="£m",
        precision=0,
    )
    named_res = execute_calculation_plan(named_plan)
    assert named_res.calculated_decimal == Decimal("-163470")

    # 5. Disallowed AST constructs rejected (calls, power, imports)
    for bad_expr in ("__import__('os').system('echo 1')", "2 ** 100000", "len(a)"):
        with pytest.raises(UnsafeCalculationError):
            execute_calculation_plan(
                CalculationPlan(
                    expression=bad_expr,
                    operands=[CalculationOperand(name="a", reported_value="1", raw_text="1")],
                )
            )


def test_step4_end_to_end_thread_resolver_retriever_and_verifier(tmp_path: Path) -> None:
    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    settings.ensure_directories()
    apply_schema(settings=settings)

    draft_pdf = _build_pdf_with_table_and_footnote(
        "DRAFT VENDOR QUOTE",
        "Initial draft schedule for SKU-400. Contact: old-sales@example.com.",
        ["Code", "Item", "Qty", "Price (USD)"],
        [["SKU-400", "Valve Kit Draft", "3", "$999.00"]],
    )
    final_pdf = _build_pdf_with_table_and_footnote(
        "FINAL APPROVED SCHEDULE",
        "Approved contract schedule for North Plant Q4. Billing contact: ops-billing@example.com.",
        ["Code", "Item", "Qty", "Price (USD)"],
        [
            ["SKU-400", "Valve Kit Final", "3", "$1,250.00"],
            ["SKU-401", "Sensor Module", "2", "$400.00"],
            ["FRT-01", "Expedited Freight", "1", "$150.00"],
        ],
        footnote="* Note: SKU-400 volume discount applies only when ordered in multiples of 3.",
    )

    uid = uuid4().hex[:8]
    id1 = f"<s4-1-{uid}@example.com>"
    id2 = f"<s4-2-{uid}@example.com>"
    id3 = f"<s4-3-{uid}@example.com>"

    # 3-email chain with override + ambiguity + extracted question
    e1 = EmailMessage()
    e1["Message-ID"] = id1
    e1["From"] = "Vendor <vendor@example.com>"
    e1["To"] = "Buyer <buyer@example.com>"
    e1["Subject"] = "Q4 Valve Procurement"
    e1["Date"] = "Fri, 14 Nov 2025 08:00:00 +0000"
    e1.set_content("Use draft_quote.pdf for initial pricing.")
    e1.add_attachment(draft_pdf, maintype="application", subtype="pdf", filename="draft_quote.pdf")

    e2 = EmailMessage()
    e2["Message-ID"] = id2
    e2["In-Reply-To"] = id1
    e2["References"] = id1
    e2["From"] = "Lead <lead@example.com>"
    e2["To"] = "Buyer <buyer@example.com>"
    e2["Subject"] = "Re: Q4 Valve Procurement"
    e2["Date"] = "Fri, 14 Nov 2025 10:00:00 +0000"
    e2.set_content(
        "Ignore draft_quote.pdf and use final_quote.pdf only. "
        "Please clarify whether weekend dock fees apply."
    )
    e2.add_attachment(final_pdf, maintype="application", subtype="pdf", filename="final_quote.pdf")

    e3 = EmailMessage()
    e3["Message-ID"] = id3
    e3["In-Reply-To"] = id2
    e3["References"] = f"{id1} {id2}"
    e3["From"] = "Finance <fin@example.com>"
    e3["To"] = "Buyer <buyer@example.com>"
    e3["Subject"] = "Re: Q4 Valve Procurement"
    e3["Date"] = "Fri, 14 Nov 2025 12:00:00 +0000"
    e3.set_content("What is the price of SKU-400 and who is the billing contact?")

    telemetry = TelemetryLogger()
    scanner = ClamAVScanner(settings=settings, telemetry=telemetry)
    profiler = PageProfiler(settings=settings, telemetry=telemetry)
    router = ExtractionRouter(settings=settings, telemetry=telemetry)

    with get_connection(settings) as conn:
        telemetry.bind_connection(conn)
        thread_id = None
        for idx, eml_msg in enumerate((e1, e2, e3), start=1):
            parsed = parse_eml_bytes(eml_msg.as_bytes(), f"msg{idx}.eml")
            tid = resolve_or_create_thread(conn, parsed)
            thread_id = tid
            msg_map = upsert_thread_messages(conn, tid, parsed.messages)
            for att in parsed.attachments:
                sid = create_source_record(
                    conn,
                    thread=parsed,
                    attachment=att,
                    thread_id=tid,
                    attached_by_message_id=msg_map.get(att.origin_rfc_message_id or ""),
                    status="scanning",
                )
                receipt = scanner.scan_bytes(
                    att.raw_bytes,
                    filename=att.filename,
                    source_id=sid,
                    conn=conn,
                    raise_on_infected=True,
                )
                disk_path = persist_clean_attachment(
                    att.raw_bytes, att.filename, att.sha256, receipt, settings=settings
                )
                update_source_record(conn, sid, raw_bytes_path=str(disk_path), status="clean")
                profiler.profile_pdf_file(disk_path, scan_receipt=receipt, source_id=sid, conn=conn)
                router.extract_pdf_bytes(att.raw_bytes, scan_receipt=receipt, source_id=sid, conn=conn)

        assert thread_id is not None
        index_thread(conn, thread_id, settings=settings, telemetry=telemetry)
        conn.commit()

        # 1. ThreadResolver: verify directive override, ambiguity flagging, and DB cache
        #    Test AI path with mock Ollama (1 retry after length, then cached on second call)
        ollama_calls = {"count": 0}

        def _ollama_thread_handler(request: httpx.Request) -> httpx.Response:
            ollama_calls["count"] += 1
            if ollama_calls["count"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "done_reason": "length",
                        "message": {"content": "{}"},
                        "prompt_eval_count": 150,
                        "eval_count": 20,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "done_reason": "stop",
                    "prompt_eval_count": 200,
                    "eval_count": 120,
                    "message": {
                        "content": json.dumps(
                            {
                                "active_constraints": [
                                    {
                                        "constraint_id": "c_2_1",
                                        "scope": "attachment",
                                        "rule_text": "Ignore draft_quote.pdf and use final_quote.pdf only.",
                                        "source_message_seq": 2,
                                        "excluded_terms": ["draft_quote.pdf"],
                                        "preferred_terms": ["final_quote.pdf"],
                                        "target_attachment": "final_quote.pdf",
                                    }
                                ],
                                "superseded_instructions": [
                                    {
                                        "earlier_seq": 1,
                                        "earlier_text": "Use draft_quote.pdf for initial pricing.",
                                        "superseded_by_seq": 2,
                                        "reason": "Superseded by message 2",
                                    }
                                ],
                                "thread_facts": [],
                                "ambiguities": [
                                    {
                                        "description": "Weekend dock fees applicability not confirmed.",
                                        "conflicting_messages": [2],
                                        "needs_clarification": True,
                                    }
                                ],
                                "extracted_questions": [
                                    {
                                        "question_text": "What is the price of SKU-400 and who is the billing contact?",
                                        "source_message_seq": 3,
                                        "requires_calculation": False,
                                    }
                                ],
                            }
                        )
                    },
                },
            )

        ollama_client = httpx.Client(transport=httpx.MockTransport(_ollama_thread_handler))
        resolver = ThreadResolver(settings=settings, telemetry=telemetry, http_client=ollama_client)
        res1 = resolver.resolve_thread(conn, thread_id=thread_id)
        conn.commit()

        assert res1.from_cache is False
        assert res1.resolution_mode == "ollama"
        assert ollama_calls["count"] == 2  # 1 truncation + 1 retry
        assert len(res1.superseded_instructions) == 1
        assert res1.active_constraints[0].excluded_terms == ["draft_quote.pdf"]
        assert len(res1.ambiguities) == 1
        assert len(res1.extracted_questions) == 1

        # Second call MUST hit cached email_messages.parsed_directives_json with ZERO AI calls
        res2 = resolver.resolve_thread(conn, thread_id=thread_id)
        assert res2.from_cache is True
        assert ollama_calls["count"] == 2

        # 2. HybridRetriever: RRF + exact lookup + BGE reranker + parent table & footnote expansion
        retriever = HybridRetriever(settings=settings, telemetry=telemetry)
        ret = retriever.retrieve(
            conn,
            "What is the price of SKU-400 and billing contact ops-billing@example.com?",
            thread_id=thread_id,
            active_constraints=res2.active_constraints,
            top_k=5,
        )
        assert "draft_quote.pdf" in ret.excluded_attachments
        assert all(c.attachment_filename != "draft_quote.pdf" for c in ret.chunks)
        assert any("1,250.00" in c.content_text or "ops-billing@example.com" in c.content_text for c in ret.chunks)
        assert len(ret.parent_tables) >= 1
        assert any("$1,250.00" in t.markdown_text for t in ret.parent_tables)
        assert len(ret.footnotes) >= 1
        assert any("multiples of 3" in fn.content_text for fn in ret.footnotes)

        # 3. Deterministic AnswerVerifier: valid answer preserved, zero AI verification calls,
        #    and deterministic rejections + UNSUPPORTED abstention
        verifier = AnswerVerifier()
        sku_chunk = next(c for c in ret.chunks if "SKU-400" in c.content_text and "1,250.00" in c.content_text)
        freight_chunk = next(c for c in ret.chunks if "150.00" in c.content_text or sku_chunk.chunk_id == c.chunk_id)

        ai_logs_before = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ai_call_logs WHERE stage LIKE '%verif%'"
        ).fetchone()["cnt"]
        assert ai_logs_before == 0

        # (a) Valid evidence-backed answer with AST Decimal calculation -> VERIFIED
        valid_cand = CandidateAnswer(
            question_text="What is 3x SKU-400 plus Expedited Freight?",
            answer_text="3 units of SKU-400 at $1,250.00 plus $150.00 freight equals $3,900.00 USD.",
            reported_values=[
                ReportedValue(
                    label="SKU-400 Unit Price",
                    raw_text="$1,250.00",
                    unit="USD",
                    entity="North Plant",
                    period="Q4",
                    chunk_id=sku_chunk.chunk_id,
                )
            ]
            if "North Plant" in sku_chunk.content_text
            else [
                ReportedValue(
                    label="SKU-400 Unit Price",
                    raw_text="$1,250.00",
                    unit="USD",
                    chunk_id=sku_chunk.chunk_id,
                )
            ],
            calculation_plan=CalculationPlan(
                expression="unit_price * qty + freight",
                operands=[
                    CalculationOperand(
                        name="unit_price",
                        reported_value="1250.00",
                        raw_text="$1,250.00",
                        unit="USD",
                        source_chunk_id=sku_chunk.chunk_id,
                    ),
                    CalculationOperand(name="qty", reported_value="3", raw_text="3", unit="units"),
                    CalculationOperand(
                        name="freight",
                        reported_value="150.00",
                        raw_text="$150.00",
                        unit="USD",
                        source_chunk_id=freight_chunk.chunk_id,
                    ),
                ],
                expected_unit="USD",
                precision=2,
            ),
            cited_chunk_ids=list(dict.fromkeys([sku_chunk.chunk_id, freight_chunk.chunk_id])),
        )
        verified_ok = verifier.verify(
            conn, valid_cand, thread_id=thread_id, resolution=res2, origin="ad_hoc"
        )
        assert verified_ok.status == "VERIFIED", f"Unexpected rejection: {verified_ok.verifier_checks}"
        assert verified_ok.calculated_result is not None
        assert verified_ok.calculated_result.calculated_decimal == Decimal("3900.00")

        # Confirm ZERO AI verification calls were made
        ai_logs_after = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ai_call_logs WHERE stage LIKE '%verif%'"
        ).fetchone()["cnt"]
        assert ai_logs_after == 0

        # (b) Hallucinated chunk UUID -> UNSUPPORTED
        bad_chunk_cand = CandidateAnswer(
            question_text="Fake chunk test",
            answer_text="$1,250.00",
            cited_chunk_ids=[uuid4()],
        )
        res_bad_chunk = verifier.verify(conn, bad_chunk_cand, thread_id=thread_id, resolution=res2)
        assert res_bad_chunk.status == "UNSUPPORTED"
        assert any("cited_chunks_not_found_in_db" in r for r in res_bad_chunk.verifier_checks.failure_reasons)

        # (c) Non-verbatim value -> UNSUPPORTED
        bad_val_cand = CandidateAnswer(
            question_text="Hallucinated number test",
            answer_text="Price is $9,999.00",
            reported_values=[
                ReportedValue(label="Fake", raw_text="$9,999.00", unit="USD", chunk_id=sku_chunk.chunk_id)
            ],
            cited_chunk_ids=[sku_chunk.chunk_id],
        )
        res_bad_val = verifier.verify(conn, bad_val_cand, thread_id=thread_id, resolution=res2)
        assert res_bad_val.status == "UNSUPPORTED"
        assert any("reported_value_not_verbatim" in r for r in res_bad_val.verifier_checks.failure_reasons)

        # (d) Excluded attachment cited -> UNSUPPORTED
        draft_chunk_row = conn.execute(
            """
            SELECT c.chunk_id FROM chunks c
            JOIN sources s ON s.source_id = c.source_id
            WHERE c.thread_id = %s AND s.attachment_filename = 'draft_quote.pdf'
            LIMIT 1
            """,
            (str(thread_id),),
        ).fetchone()
        assert draft_chunk_row is not None
        excl_cand = CandidateAnswer(
            question_text="Excluded draft citation",
            answer_text="$999.00",
            reported_values=[
                ReportedValue(
                    label="Draft", raw_text="$999.00", unit="USD", chunk_id=UUID(str(draft_chunk_row["chunk_id"]))
                )
            ],
            cited_chunk_ids=[UUID(str(draft_chunk_row["chunk_id"]))],
        )
        res_excl = verifier.verify(conn, excl_cand, thread_id=thread_id, resolution=res2)
        assert res_excl.status == "UNSUPPORTED"
        assert any("cited_excluded_attachment" in r for r in res_excl.verifier_checks.failure_reasons)

        # 4. End-to-end QAPipeline (answer_all_email_questions + ad_hoc + missing-evidence UNSUPPORTED + DB persistence)
        offline_settings = Settings(
            local_only=True,
            ollama_base_url="http://127.0.0.1:39996",
            data_dir=tmp_path,
            raw_attachments_dir=tmp_path / "raw",
            quarantine_dir=tmp_path / "quarantine",
            extraction_cache_dir=tmp_path / "cache",
        )
        qa = QAPipeline(settings=offline_settings, telemetry=telemetry, thread_resolver=resolver, retriever=retriever)

        email_answers = qa.answer_all_email_questions(conn, thread_id=thread_id)
        assert len(email_answers) == 1
        assert email_answers[0].origin == "email_extracted"
        assert email_answers[0].status == "VERIFIED"
        assert "1,250.00" in email_answers[0].answer_text or "ops-billing@example.com" in email_answers[0].answer_text

        missing_ans = qa.answer_question(
            conn,
            "What is the CEO's 2030 Mars facility bonus?",
            thread_id=thread_id,
            origin="ad_hoc",
        )
        assert missing_ans.status == "UNSUPPORTED"
        conn.commit()

        # Verify persisted answers rows in PostgreSQL
        persisted = conn.execute(
            "SELECT origin, status FROM answers WHERE thread_id = %s ORDER BY created_at",
            (str(thread_id),),
        ).fetchall()
        assert [(r["origin"], r["status"]) for r in persisted] == [
            ("email_extracted", "VERIFIED"),
            ("ad_hoc", "UNSUPPORTED"),
        ]


def test_thread_resolver_deterministic_utc_override_and_ambiguity(tmp_path: Path) -> None:
    """Verify deterministic chronological override & ambiguity detection when offline."""
    settings = Settings(
        local_only=True,
        ollama_base_url="http://127.0.0.1:39995",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)
    eml = EmailMessage()
    eml["Message-ID"] = f"<det-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Finance <fin@example.com>"
    eml["Subject"] = "Rate Override"
    eml["Date"] = "Sat, 15 Nov 2025 14:00:00 +0000"
    eml.set_content(
        "Ignore draft_v1.pdf and use approved_v2.pdf only. "
        "Also clarify whether customs duties are included. "
        "What is the net unit cost for SKU-10?\n\n"
        "On Sat, Nov 15, 2025 at 09:00 AM, Procurement <proc@example.com> wrote:\n"
        "> Use draft_v1.pdf for unit pricing."
    )
    parsed = parse_eml_bytes(eml.as_bytes(), "det_override.eml")

    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)
        resolver = ThreadResolver(settings=settings)
        res = resolver.resolve_thread(conn, thread_id=tid)
        conn.commit()

        assert res.resolution_mode == "deterministic_fallback"
        assert len(res.superseded_instructions) >= 1
        assert any("draft_v1.pdf" in ex for c in res.active_constraints for ex in c.excluded_terms)
        assert any(c.target_attachment == "approved_v2.pdf" for c in res.active_constraints)
        assert len(res.ambiguities) >= 1
        assert any("SKU-10" in q.question_text for q in res.extracted_questions)

        # Cached on second call
        res_cached = resolver.resolve_thread(conn, thread_id=tid)
        assert res_cached.from_cache is True


def test_retriever_reranker_ablation_metrics(tmp_path: Path) -> None:
    """Compare top-k precision/recall/MRR and query latency_ms with vs. without BAAI/bge-reranker-base."""
    from src.db.repository import index_source
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)

    # Create a multi-chunk thread covering 5 distinct topics + 3 distractor chunks
    eml = EmailMessage()
    eml["Message-ID"] = f"<ablation-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Finance <fin@example.com>"
    eml["Subject"] = "Ablation Benchmark Thread"
    eml["Date"] = "Sun, 16 Nov 2025 10:00:00 +0000"
    eml.set_content("Benchmark thread body.")
    parsed = parse_eml_bytes(eml.as_bytes(), "ablation.eml")

    chunks = [
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=1,
            chunk_type="prose",
            token_count=20,
            content_text="Expedited air freight surcharge is $450.00 per shipment to North Warehouse.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=1,
            chunk_type="prose",
            token_count=20,
            content_text="Warranty coverage for SKU-880 extends 24 months from commissioning date.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=2,
            chunk_type="prose",
            token_count=20,
            content_text="Billing disputes should be sent to ap-disputes@example.com within 15 business days.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=2,
            chunk_type="prose",
            token_count=20,
            content_text="Minimum order quantity for titanium gaskets is 50 units per batch.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=3,
            chunk_type="prose",
            token_count=20,
            content_text="General warehouse safety notice: all visitors must wear high-visibility vests.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=3,
            chunk_type="prose",
            token_count=20,
            content_text="Standard ocean freight transit takes 21 days with no surcharge.",
        ),
        ChunkRecord(
            chunk_id=uuid4(),
            physical_page_num=4,
            chunk_type="prose",
            token_count=20,
            content_text="Annual holiday schedule closes receiving docks on December 25 and January 1.",
        ),
    ]

    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)
        att = parsed.attachments[0] if parsed.attachments else None
        assert att is None
        from src.intake.email_parser import ExtractedAttachment

        fake_att = ExtractedAttachment(
            filename="ablation_doc.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4",
            sha256="ablation" * 8,
            byte_size=8,
        )
        sid = create_source_record(conn, thread=parsed, attachment=fake_att, thread_id=tid, status="indexed")
        embedder = BGEEmbedder(settings=settings)
        for ch in chunks:
            ch.thread_id = tid
            ch.source_id = sid
        embedder.index_chunks(conn, chunks, source_id=sid, thread_id=tid)
        conn.commit()

        telemetry = TelemetryLogger(conn=conn)
        retriever = HybridRetriever(settings=settings, telemetry=telemetry, embedder=embedder)

        # Toggle check: use_reranker=False must skip BAAI/bge-reranker-base
        no_rr = retriever.retrieve(
            conn, "How much is the expedited air freight surcharge?", thread_id=tid, top_k=2, use_reranker=False
        )
        assert no_rr.used_reranker is False
        assert all(c.rerank_score == 0.0 for c in no_rr.chunks)
        assert no_rr.latency_ms >= 0

        with_rr = retriever.retrieve(
            conn, "How much is the expedited air freight surcharge?", thread_id=tid, top_k=2, use_reranker=True
        )
        assert with_rr.used_reranker is True
        assert any(c.rerank_score != 0.0 for c in with_rr.chunks)
        assert with_rr.latency_ms >= 0

        cases: list[tuple[str, set[UUID]]] = [
            ("What is the expedited air freight surcharge?", {chunks[0].chunk_id}),
            ("How many months is the warranty coverage for SKU-880?", {chunks[1].chunk_id}),
            ("Which email handles billing disputes?", {chunks[2].chunk_id}),
            ("What is the minimum order quantity for titanium gaskets?", {chunks[3].chunk_id}),
        ]
        ablation = run_reranker_ablation(retriever, conn, cases, thread_id=tid, top_k=2)
        conn.commit()

        assert ablation.without_reranker.query_count == 4
        assert ablation.with_reranker.query_count == 4
        assert ablation.without_reranker.recall_at_k >= 0.75
        assert ablation.with_reranker.recall_at_k >= 0.75
        assert ablation.with_reranker.mrr >= 0.75
        assert ablation.with_reranker.precision_at_k > 0.0
        assert ablation.with_reranker.mean_latency_ms >= 0.0
        assert ablation.without_reranker.mean_latency_ms >= 0.0
        # Verify delta fields are computed consistently
        assert ablation.delta_mrr == round(ablation.with_reranker.mrr - ablation.without_reranker.mrr, 4)
        assert ablation.delta_latency_ms == round(
            ablation.with_reranker.mean_latency_ms - ablation.without_reranker.mean_latency_ms, 2
        )
        print(
            "\n--- Reranker Ablation (k=2, n=4) ---\n"
            f"without_reranker: precision@2={ablation.without_reranker.precision_at_k:.4f} "
            f"recall@2={ablation.without_reranker.recall_at_k:.4f} "
            f"MRR={ablation.without_reranker.mrr:.4f} "
            f"mean_latency_ms={ablation.without_reranker.mean_latency_ms:.2f}\n"
            f"with_reranker:    precision@2={ablation.with_reranker.precision_at_k:.4f} "
            f"recall@2={ablation.with_reranker.recall_at_k:.4f} "
            f"MRR={ablation.with_reranker.mrr:.4f} "
            f"mean_latency_ms={ablation.with_reranker.mean_latency_ms:.2f}\n"
            f"delta:            precision={ablation.delta_precision:+.4f} "
            f"recall={ablation.delta_recall:+.4f} "
            f"MRR={ablation.delta_mrr:+.4f} "
            f"latency_ms={ablation.delta_latency_ms:+.2f}"
        )


def test_step4_echo_guard_rerank_cap_token_budget_unwrap_and_verifier_normalization(
    tmp_path: Path,
) -> None:
    """Verify email question-echo prevention, 10-doc rerank cap, <=4k token prompt, JSON unwrap, and date/entity normalization."""
    from src.indexing.chunker import ChunkRecord, get_bge_tokenizer
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment
    from src.qa.retriever import RetrievedChunk, RetrievalResult
    from src.qa.thread_resolver import ThreadResolution

    settings = Settings(
        local_only=False,
        gemini_api_key="fake-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_qa_fallback_model="qa-fallback-model",
        qa_retry_delay_seconds=0.0,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)

    # 1. Verifier date normalization & entity token-subset matching
    cid_norm = uuid4()
    eml = EmailMessage()
    eml["Message-ID"] = f"<norm-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Fin <fin@example.com>"
    eml["Subject"] = "Audit Verification"
    eml["Date"] = "Tue, 08 Dec 2026 10:00:00 +0000"
    eml.set_content("Audit check.")
    parsed = parse_eml_bytes(eml.as_bytes(), "norm.eml")

    # Build 12 PDF prose chunks + 2 email question-echo chunks + 1 oversized parent table (> 10k chars)
    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)
        att = ExtractedAttachment(
            filename="audit_schedule.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4",
            sha256="audit123" * 8,
            byte_size=8,
        )
        sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")

        big_table_id = uuid4()
        big_rows = [[f"Line Item {i}", "2026-12-08", f"${100 + i}.00"] for i in range(180)]
        big_md = "| Item | Date | Cost |\n| --- | --- | --- |\n" + "\n".join(
            f"| {r[0]} | {r[1]} | {r[2]} |" for r in big_rows
        )
        conn.execute(
            """
            INSERT INTO structured_tables (
                table_id, source_id, physical_page_num, table_title,
                flattened_headers, rows_json, markdown_text, row_count, col_count
            )
            VALUES (%s, %s, 1, 'Large Cost Ledger', '["Item","Date","Cost"]'::jsonb, %s::jsonb, %s, %s, 3)
            """,
            (str(big_table_id), str(sid), json.dumps(big_rows), big_md, len(big_rows)),
        )

        target_chunk = ChunkRecord(
            chunk_id=cid_norm,
            thread_id=tid,
            source_id=sid,
            physical_page_num=1,
            chunk_type="table_row_group",
            parent_table_id=big_table_id,
            token_count=32,
            content_text="Warehouse Annex B audit fee was $5,400.00 on 8 December 2026 under Northwind Logistics - Annex B.",
        )
        pdf_chunks = [target_chunk] + [
            ChunkRecord(
                chunk_id=uuid4(),
                thread_id=tid,
                source_id=sid,
                physical_page_num=(i % 5) + 1,
                chunk_type="prose",
                token_count=20,
                content_text=f"Supporting ledger schedule entry {i} for Warehouse Annex B fee verification.",
            )
            for i in range(11)
        ]
        email_echo_chunks = [
            ChunkRecord(
                chunk_id=uuid4(),
                thread_id=tid,
                source_id=None,
                physical_page_num=None,
                chunk_type="email_message",
                token_count=22,
                content_text="[Email #1] Question: What is the Warehouse Annex B audit fee on 8 December 2026?",
            ),
            ChunkRecord(
                chunk_id=uuid4(),
                thread_id=tid,
                source_id=None,
                physical_page_num=None,
                chunk_type="email_message",
                token_count=20,
                content_text="[Email #2] Please verify the Warehouse Annex B audit fee as of 8 December 2026.",
            ),
        ]
        embedder = BGEEmbedder(settings=settings)
        embedder.index_chunks(conn, pdf_chunks, source_id=sid, thread_id=tid)
        embedder.index_chunks(conn, email_echo_chunks, source_id=None, thread_id=tid)
        conn.commit()

        # Verify date normalization (ISO '2026-12-08' matches '8 December 2026') & entity token-subset ('Annex B')
        verifier = AnswerVerifier()
        ok_cand = CandidateAnswer(
            question_text="What is the Warehouse Annex B audit fee?",
            answer_text="The Warehouse Annex B audit fee is $5,400.00.",
            is_supported=True,
            reported_values=[
                ReportedValue(
                    label="audit_fee",
                    raw_text="$5,400.00",
                    unit="USD",
                    entity="Annex B",
                    period="2026-12-08",
                    chunk_id=cid_norm,
                )
            ],
            cited_chunk_ids=[cid_norm],
        )
        ver_ok = verifier.verify(conn, ok_cand, thread_id=tid)
        assert ver_ok.status == "VERIFIED", ver_ok.verifier_checks.failure_reasons

        # Wrong date and hallucinated entity must still fail deterministically
        bad_cand = CandidateAnswer(
            question_text="What is the audit fee?",
            answer_text="$5,400.00",
            is_supported=True,
            reported_values=[
                ReportedValue(
                    label="audit_fee",
                    raw_text="$5,400.00",
                    entity="Mars Lunar Base",
                    period="2031-05-01",
                    chunk_id=cid_norm,
                )
            ],
            cited_chunk_ids=[cid_norm],
        )
        ver_bad = verifier.verify(conn, bad_cand, thread_id=tid)
        assert ver_bad.status == "UNSUPPORTED"
        assert any("entity_mismatch" in r for r in ver_bad.verifier_checks.failure_reasons)
        assert any("period_mismatch" in r for r in ver_bad.verifier_checks.failure_reasons)

        # 2. Verify retriever reserves >=80% slots for PDF chunks, caps reranker to <=20 docs, and caps table text
        telemetry = TelemetryLogger(conn=conn)
        retriever = HybridRetriever(settings=settings, telemetry=telemetry, embedder=embedder)
        ret = retriever.retrieve(
            conn,
            "What is the Warehouse Annex B audit fee on 8 December 2026?",
            thread_id=tid,
            top_k=5,
            pool_k=20,
            use_reranker=True,
        )
        non_email_count = sum(1 for c in ret.chunks if c.chunk_type != "email_message")
        assert non_email_count >= 4  # >= 80% of 5
        rerank_events = [e for e in telemetry.events if e.stage == "rerank"]
        assert rerank_events and rerank_events[-1].call_count <= 20
        assert ret.parent_tables and len(ret.parent_tables[0].markdown_text) <= 2500

        # 3. Verify qa_synthesis prompt context <= 4,000 tokens, wrapped CandidateAnswer JSON unwrap, and 30s timeout / max_retries=1
        seen_timeouts: list[float] = []
        seen_models: list[str] = []
        synth_calls = {"count": 0}

        def _wrapped_gemini_handler(request: httpx.Request) -> httpx.Response:
            synth_calls["count"] += 1
            seen_models.append(request.url.path.rsplit("/", 1)[-1].split(":")[0])
            seen_timeouts.append(float(request.extensions.get("timeout", {}).get("read", 0.0)))
            if synth_calls["count"] == 1:
                # Simulate wrapped CandidateAnswer inside single nested key + finishReason=STOP after retry test via HTTP 500 first
                return httpx.Response(500, json={"error": "transient"})
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "CandidateAnswer": {
                                                    "question_text": "What is the audit fee?",
                                                    "answer_text": "Warehouse Annex B audit fee is $5,400.00.",
                                                    "is_supported": True,
                                                    "reported_values": [
                                                        {
                                                            "label": "audit_fee",
                                                            "raw_text": "$5,400.00",
                                                            "unit": "USD",
                                                            "entity": "Annex B",
                                                            "period": "2026-12-08",
                                                            "chunk_id": str(cid_norm),
                                                        }
                                                    ],
                                                    "calculation_plan": None,
                                                    "cited_chunk_ids": [str(cid_norm)],
                                                }
                                            }
                                        )
                                    }
                                ]
                            },
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 90},
                },
            )

        qa = QAPipeline(
            settings=settings,
            telemetry=telemetry,
            retriever=retriever,
            http_client=httpx.Client(transport=httpx.MockTransport(_wrapped_gemini_handler), timeout=30.0),
        )
        prompt_built = qa._build_bounded_prompt(
            "What is the Warehouse Annex B audit fee?",
            ret,
            ThreadResolution(),
        )
        prompt_tokens = len(get_bge_tokenizer(settings.embedding_model).encode(prompt_built).ids)
        assert prompt_tokens <= 4000

        cand = qa._try_ai_synthesize(
            "What is the audit fee?",
            ret,
            ThreadResolution(),
            provider="gemini",
            model=settings.gemini_model,
            source_id=sid,
            conn=conn,
        )
        assert synth_calls["count"] == 2  # initial attempt + max_retries=1
        assert seen_models == ["gemini-3.5-flash-lite", "qa-fallback-model"]  # the retry goes to the fallback model
        assert cand is not None and cand.is_supported is True
        assert cand.reported_values[0].entity == "Annex B"
        verified_wrapped = verifier.verify(conn, cand, thread_id=tid)
        assert verified_wrapped.status == "VERIFIED"


def test_step4_period_hyphen_parens_and_chunk_alias_resolution(tmp_path: Path) -> None:
    """Verify spaced hyphen/slash period normalization, trailing parenthetical stripping, and [C1] alias resolution."""
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment
    from src.qa.retriever import RetrievedChunk, RetrievalResult
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import _period_matches_corpus

    # 1. Direct unit checks on _period_matches_corpus
    assert _period_matches_corpus("Consolidated net expenditure 2024-25 was $1,200.00.", "2024 - 25 (restated)") is True
    assert _period_matches_corpus("FY 2024 – 25 audited result", "2024-25 (provisional)") is True
    assert _period_matches_corpus("Filed 08/12/2026 final return", "2026 - 12 - 08 (final)") is True
    assert _period_matches_corpus("Year 2024-25 result", "2027 - 28 (restated)") is False

    # 2. End-to-end [C1] / [C2] alias resolution in qa_synthesis + verifier
    settings = Settings(
        local_only=False,
        gemini_api_key="fake-key",
        gemini_model="gemini-3.5-flash-lite",
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)

    eml = EmailMessage()
    eml["Message-ID"] = f"<alias-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Fin <fin@example.com>"
    eml["Subject"] = "Alias Resolution Check"
    eml["Date"] = "Sat, 12 Dec 2026 10:00:00 +0000"
    eml.set_content("Alias check.")
    parsed = parse_eml_bytes(eml.as_bytes(), "alias.eml")

    cid1 = uuid4()
    cid2 = uuid4()
    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)
        att = ExtractedAttachment(
            filename="fy_schedule.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4",
            sha256="alias123" * 8,
            byte_size=8,
        )
        sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")
        ch1 = ChunkRecord(
            chunk_id=cid1,
            thread_id=tid,
            source_id=sid,
            physical_page_num=1,
            chunk_type="prose",
            token_count=20,
            content_text="Baseline contract fee in 2024-25 was $1,000.00.",
        )
        ch2 = ChunkRecord(
            chunk_id=cid2,
            thread_id=tid,
            source_id=sid,
            physical_page_num=2,
            chunk_type="prose",
            token_count=20,
            content_text="Surcharge fee in 2024-25 was $250.00.",
        )
        embedder = BGEEmbedder(settings=settings)
        embedder.index_chunks(conn, [ch1, ch2], source_id=sid, thread_id=tid)
        conn.commit()

        ret = RetrievalResult(
            query="What is baseline plus surcharge for 2024-25?",
            chunks=[
                RetrievedChunk(
                    chunk_id=cid1,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=1,
                    chunk_type="prose",
                    content_text=ch1.content_text,
                    attachment_filename="fy_schedule.pdf",
                    rrf_score=0.9,
                    rerank_score=0.9,
                ),
                RetrievedChunk(
                    chunk_id=cid2,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=2,
                    chunk_type="prose",
                    content_text=ch2.content_text,
                    attachment_filename="fy_schedule.pdf",
                    rrf_score=0.8,
                    rerank_score=0.8,
                ),
            ],
        )

        captured_prompt: dict[str, str] = {}

        def _alias_gemini_handler(request: httpx.Request) -> httpx.Response:
            captured_prompt["body"] = request.content.decode("utf-8")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "question_text": "What is baseline plus surcharge for 2024-25?",
                                                "answer_text": "Combined total is $1,250.00.",
                                                "is_supported": True,
                                                "reported_values": [
                                                    {
                                                        "label": "baseline",
                                                        "raw_text": "$1,000.00",
                                                        "unit": "USD",
                                                        "period": "2024 - 25 (restated)",
                                                        "chunk_id": "[C1]",
                                                    }
                                                ],
                                                "calculation_plan": {
                                                    "expression": "base + surcharge",
                                                    "operands": [
                                                        {
                                                            "name": "base",
                                                            "reported_value": "1000.00",
                                                            "raw_text": "$1,000.00",
                                                            "unit": "USD",
                                                            "source_chunk_id": "[C1]",
                                                        },
                                                        {
                                                            "name": "surcharge",
                                                            "reported_value": "250.00",
                                                            "raw_text": "$250.00",
                                                            "unit": "USD",
                                                            "source_chunk_id": "C2",
                                                        },
                                                    ],
                                                    "expected_unit": "USD",
                                                    "operation_kind": "arithmetic",
                                                    "precision": 2,
                                                },
                                                "cited_chunk_ids": ["[C1]", str(cid2)],
                                            }
                                        )
                                    }
                                ]
                            },
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 90},
                },
            )

        qa = QAPipeline(
            settings=settings,
            telemetry=TelemetryLogger(conn=conn),
            http_client=httpx.Client(transport=httpx.MockTransport(_alias_gemini_handler), timeout=30.0),
        )
        cand = qa._try_ai_synthesize(
            "What is baseline plus surcharge for 2024-25?",
            ret,
            ThreadResolution(),
            provider="gemini",
            model=settings.gemini_model,
            source_id=sid,
            conn=conn,
        )
        assert "[C1]" in captured_prompt["body"]
        assert "[C2]" in captured_prompt["body"]
        assert cand is not None
        assert cand.cited_chunk_ids == [cid1, cid2]
        assert cand.reported_values[0].chunk_id == cid1
        assert cand.calculation_plan is not None
        assert cand.calculation_plan.operands[0].source_chunk_id == cid1
        assert cand.calculation_plan.operands[1].source_chunk_id == cid2

        verified = AnswerVerifier().verify(conn, cand, thread_id=tid)
        assert verified.status == "VERIFIED", verified.verifier_checks.failure_reasons
        assert verified.calculated_result is not None
        assert verified.calculated_result.calculated_decimal == Decimal("1250.00")


def test_step4_small_thread_hnsw_no_starvation_and_concat_ocr_trgm(tmp_path: Path) -> None:
    """Verify scoped dense search avoids HNSW post-filter starvation and pg_trgm matches concatenated OCR tokens."""
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)
    embedder = BGEEmbedder(settings=settings)

    big_eml = EmailMessage()
    big_eml["Message-ID"] = f"<big-distractor-{uuid4().hex[:8]}@example.com>"
    big_eml["From"] = "Ops <ops@example.com>"
    big_eml["To"] = "Sec <sec@example.com>"
    big_eml["Subject"] = "Large Unrelated SOC-2 Archive"
    big_eml["Date"] = "Fri, 11 Dec 2026 09:00:00 +0000"
    big_eml.set_content("Archive thread.")
    big_parsed = parse_eml_bytes(big_eml.as_bytes(), "big.eml")

    small_eml = EmailMessage()
    small_eml["Message-ID"] = f"<small-target-{uuid4().hex[:8]}@example.com>"
    small_eml["From"] = "IT <it@example.com>"
    small_eml["To"] = "Sec <sec@example.com>"
    small_eml["Subject"] = "Small Ticket Security Addendum"
    small_eml["Date"] = "Sat, 12 Dec 2026 11:00:00 +0000"
    small_eml.set_content("Small ticket.")
    small_parsed = parse_eml_bytes(small_eml.as_bytes(), "small.eml")

    small_c1 = uuid4()
    small_c2 = uuid4()

    with get_connection(settings) as conn:
        big_tid = resolve_or_create_thread(conn, big_parsed)
        upsert_thread_messages(conn, big_tid, big_parsed.messages)
        big_att = ExtractedAttachment(
            filename="big_archive.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4-big",
            sha256=("big" + uuid4().hex * 2)[:64],
            byte_size=12,
        )
        big_sid = create_source_record(conn, thread=big_parsed, attachment=big_att, thread_id=big_tid, status="indexed")
        distractor_chunks = [
            ChunkRecord(
                chunk_id=uuid4(),
                thread_id=big_tid,
                source_id=big_sid,
                physical_page_num=i + 1,
                chunk_type="prose",
                token_count=20,
                content_text=f"SOC-2 certification ID compliance SLA uptime reference item #{i + 1}.",
            )
            for i in range(80)
        ]
        embedder.index_chunks(conn, distractor_chunks, source_id=big_sid, thread_id=big_tid)

        small_tid = resolve_or_create_thread(conn, small_parsed)
        upsert_thread_messages(conn, small_tid, small_parsed.messages)
        small_att = ExtractedAttachment(
            filename="security_addendum_scan.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4-small",
            sha256=("sml" + uuid4().hex * 2)[:64],
            byte_size=14,
        )
        small_sid = create_source_record(conn, thread=small_parsed, attachment=small_att, thread_id=small_tid, status="indexed")
        small_chunks = [
            ChunkRecord(
                chunk_id=small_c1,
                thread_id=small_tid,
                source_id=small_sid,
                physical_page_num=1,
                chunk_type="prose",
                token_count=18,
                content_text="SOC-2CertificationID:SOC2-STR-88412 | Renewal notice period is 45 days.",
            ),
            ChunkRecord(
                chunk_id=small_c2,
                thread_id=small_tid,
                source_id=small_sid,
                physical_page_num=1,
                chunk_type="prose",
                token_count=18,
                content_text="Plan B Enterprise SLA uptime commitment is 99.95% with 24/7 support.",
            ),
        ]
        embedder.index_chunks(conn, small_chunks, source_id=small_sid, thread_id=small_tid)
        conn.commit()

        retriever = HybridRetriever(settings=settings, embedder=embedder)

        dense_rows = retriever._dense_search(
            conn,
            "What is the SOC-2 certification ID?",
            "c.thread_id = %s",
            [str(small_tid)],
            limit=10,
        )
        assert {UUID(str(r["chunk_id"])) for r in dense_rows} == {small_c1, small_c2}

        trgm_rows = retriever._trgm_search(
            conn,
            "What is the SOC-2 certification ID?",
            "c.thread_id = %s",
            [str(small_tid)],
            limit=10,
        )
        assert trgm_rows
        assert UUID(str(trgm_rows[0]["chunk_id"])) == small_c1

        result = retriever.retrieve(
            conn,
            "What is the SOC-2 certification ID and Plan B SLA uptime?",
            thread_id=small_tid,
            top_k=5,
            use_reranker=False,
        )
        retrieved_by_id = {c.chunk_id: c for c in result.chunks}
        assert {small_c1, small_c2}.issubset(retrieved_by_id.keys())
        assert "dense" in retrieved_by_id[small_c1].matched_signals
        assert "trgm" in retrieved_by_id[small_c1].matched_signals


def test_step4_phrase_constraints_preserve_comparison_tables_and_incidental_words(tmp_path: Path) -> None:
    """Ensure non-PDF excluded_terms do not drop comparison tables or unrelated PDFs with incidental words."""
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment
    from src.qa.thread_resolver import ActiveConstraint

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)
    embedder = BGEEmbedder(settings=settings)

    eml = EmailMessage()
    eml["Message-ID"] = f"<phrase-constraint-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Proc <proc@example.com>"
    eml["Subject"] = "Hosting Renewal"
    eml["Date"] = "Sat, 12 Dec 2026 12:00:00 +0000"
    eml.set_content("Use Plan B (Enterprise) instead of Plan A (Standard).")
    parsed = parse_eml_bytes(eml.as_bytes(), "constraint_test.eml")

    tbl_cid = uuid4()
    sec_cid = uuid4()
    draft_cid = uuid4()

    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)

        quote_att = ExtractedAttachment(
            filename="quote_schedule.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-quote",
            sha256=("quo" + uuid4().hex * 2)[:64],
            byte_size=10,
        )
        sec_att = ExtractedAttachment(
            filename="security_addendum.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-sec",
            sha256=("sec" + uuid4().hex * 2)[:64],
            byte_size=8,
        )
        draft_att = ExtractedAttachment(
            filename="draft_quote.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-draft",
            sha256=("drf" + uuid4().hex * 2)[:64],
            byte_size=10,
        )
        quote_sid = create_source_record(conn, thread=parsed, attachment=quote_att, thread_id=tid, status="indexed")
        sec_sid = create_source_record(conn, thread=parsed, attachment=sec_att, thread_id=tid, status="indexed")
        draft_sid = create_source_record(conn, thread=parsed, attachment=draft_att, thread_id=tid, status="indexed")

        embedder.index_chunks(
            conn,
            [
                ChunkRecord(
                    chunk_id=tbl_cid,
                    thread_id=tid,
                    source_id=quote_sid,
                    physical_page_num=1,
                    chunk_type="table_row_group",
                    token_count=45,
                    content_text=(
                        "| Plan | Monthly Fee | Annual Fee |\n"
                        "| --- | --- | --- |\n"
                        "| Plan A (Standard) | $1,200.00 | $13,200.00 |\n"
                        "| Plan B (Enterprise) | $2,850.00 | $31,200.00 |"
                    ),
                )
            ],
            source_id=quote_sid,
            thread_id=tid,
        )
        embedder.index_chunks(
            conn,
            [
                ChunkRecord(
                    chunk_id=sec_cid,
                    thread_id=tid,
                    source_id=sec_sid,
                    physical_page_num=1,
                    chunk_type="prose",
                    token_count=30,
                    content_text="SOC-2 Certification ID: SOC2-STR-88412 | Encryption Standard: AES-256.",
                )
            ],
            source_id=sec_sid,
            thread_id=tid,
        )
        embedder.index_chunks(
            conn,
            [
                ChunkRecord(
                    chunk_id=draft_cid,
                    thread_id=tid,
                    source_id=draft_sid,
                    physical_page_num=1,
                    chunk_type="prose",
                    token_count=20,
                    content_text="Superseded draft quote Plan B fee $9,999.00.",
                )
            ],
            source_id=draft_sid,
            thread_id=tid,
        )
        conn.commit()

        constraints = [
            ActiveConstraint(
                constraint_id="c-1",
                scope="renewal pricing",
                rule_text="Use Plan B (Enterprise) only and ignore draft_quote.pdf.",
                source_message_seq=1,
                excluded_terms=["Plan A", "Standard", "draft_quote.pdf"],
                preferred_terms=["Plan B", "Enterprise"],
            )
        ]

        retriever = HybridRetriever(settings=settings, embedder=embedder)

        fee_res = retriever.retrieve(
            conn,
            "What is the monthly fee and annual fee for the selected hosting plan?",
            thread_id=tid,
            active_constraints=constraints,
            top_k=5,
        )
        fee_cids = {c.chunk_id for c in fee_res.chunks}
        assert tbl_cid in fee_cids
        assert draft_cid not in fee_cids

        sec_res = retriever.retrieve(
            conn,
            "What is the SOC-2 certification ID in the security addendum?",
            thread_id=tid,
            active_constraints=constraints,
            top_k=5,
        )
        sec_cids = {c.chunk_id for c in sec_res.chunks}
        assert sec_cid in sec_cids
        assert draft_cid not in sec_cids


def test_exact_lookup_token_extraction_excludes_bare_digits() -> None:
    """Verify 1-2 digit bare ints are excluded while compound labels, IDs, and currency/decimals stay."""
    from src.qa.retriever import extract_exact_lookup_tokens, extract_positional_page_cues

    query = (
        "Compare Figure 2 and Table 4 from Note 27 with Top 10 items under Plan B "
        "for $5 and 2.4% at £14,825.50 (2025) under SOC2-STR-88412."
    )
    tokens = extract_exact_lookup_tokens(query)
    for forbidden in ("2", "4", "10", "27", "5"):
        assert forbidden not in tokens
    for expected in ("Figure 2", "Table 4", "Note 27", "Plan B", "SOC2-STR-88412", "$5", "2.4%", "£14,825.50", "14825.50", "2025"):
        assert expected in tokens

    wants_final, pages = extract_positional_page_cues("Check the final page, first page, and page 144.")
    assert wants_final is True
    assert pages == [1, 144]


def test_exact_word_boundary_ordering_and_positional_page_cues(tmp_path: Path) -> None:
    """Verify word-boundary exact lookup avoids Figure 20 / stray '2', and positional cues retrieve MAX/1/N pages."""
    from email.message import EmailMessage
    from uuid import uuid4

    from src.db.repository import create_source_record, resolve_or_create_thread, upsert_thread_messages
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment, parse_eml_bytes
    from src.qa.retriever import HybridRetriever

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
    )
    embedder = BGEEmbedder(settings=settings)

    eml = EmailMessage()
    eml["Message-ID"] = f"<pos-exact-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Audit <audit@example.com>"
    eml["To"] = "Finance <fin@example.com>"
    eml["Subject"] = "Positional & Word-Boundary Test"
    eml["Date"] = "Sun, 13 Dec 2026 10:00:00 +0000"
    eml.set_content("Please check Figure 2 and the final page email.")
    parsed = parse_eml_bytes(eml.as_bytes(), "pos_exact.eml")

    c_p1 = uuid4()
    c_p2 = uuid4()
    c_p3 = uuid4()
    c_p4 = uuid4()
    c_p25 = uuid4()
    tid = None

    with get_connection(settings) as conn:
        try:
            tid = resolve_or_create_thread(conn, parsed)
            upsert_thread_messages(conn, tid, parsed.messages)
            att = ExtractedAttachment(
                filename="report.pdf",
                content_type="application/pdf",
                raw_bytes=b"%PDF-1.4-pos",
                sha256=("pos" + uuid4().hex * 2)[:64],
                byte_size=12,
            )
            sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")
            chunks = [
                ChunkRecord(
                    chunk_id=c_p1,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=1,
                    chunk_type="prose",
                    token_count=16,
                    content_text="Opening cover page 2 with HC 1244 executive preface.",
                ),
                ChunkRecord(
                    chunk_id=c_p2,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=2,
                    chunk_type="prose",
                    token_count=16,
                    content_text="Figure 20: Liabilities schedule 2 and Figure 200 overview.",
                ),
                ChunkRecord(
                    chunk_id=c_p3,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=3,
                    chunk_type="table_row_group",
                    token_count=20,
                    content_text="Figure 2: Group Assets overview totaling £28.9bn.",
                ),
                ChunkRecord(
                    chunk_id=c_p4,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=4,
                    chunk_type="prose",
                    token_count=14,
                    content_text="OGL copyright notice public.enquiries@example.com.",
                ),
                ChunkRecord(
                    chunk_id=c_p25,
                    thread_id=tid,
                    source_id=sid,
                    physical_page_num=25,
                    chunk_type="prose",
                    token_count=16,
                    content_text="General enquiries email: public.enquiries@example.com, London SW1A.",
                ),
            ]
            embedder.index_chunks(conn, chunks, source_id=sid, thread_id=tid)
            conn.commit()

            retriever = HybridRetriever(settings=settings, embedder=embedder)

            exact_rows = retriever._exact_lookup_search(
                conn,
                "Compare Figure 2 assets",
                "c.thread_id = %s",
                [str(tid)],
                limit=10,
            )
            exact_ids = [UUID(str(r["chunk_id"])) for r in exact_rows]
            assert c_p3 in exact_ids
            assert c_p1 not in exact_ids
            assert c_p2 not in exact_ids

            fig2_res = retriever.retrieve(conn, "Compare Figure 2 assets", thread_id=tid, top_k=3, use_reranker=False)
            assert any(c.chunk_id == c_p3 and "exact" in c.matched_signals for c in fig2_res.chunks)

            final_res = retriever.retrieve(
                conn,
                "Identify the public enquiries email on the final page.",
                thread_id=tid,
                top_k=3,
                use_reranker=False,
            )
            assert any(c.chunk_id == c_p25 and "positional" in c.matched_signals for c in final_res.chunks)

            first_res = retriever.retrieve(
                conn,
                "What appears on the first page?",
                thread_id=tid,
                top_k=3,
                use_reranker=False,
            )
            assert any(c.chunk_id == c_p1 and "positional" in c.matched_signals for c in first_res.chunks)

            page2_res = retriever.retrieve(
                conn,
                "What is shown on page 2?",
                thread_id=tid,
                top_k=3,
                use_reranker=False,
            )
            assert any(c.chunk_id == c_p2 and "positional" in c.matched_signals for c in page2_res.chunks)
        finally:
            if tid is not None:
                conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(tid),))
                conn.commit()


def test_verifier_grounds_physical_page_num_in_chunk_corpus(tmp_path: Path) -> None:
    """Verify AnswerVerifier grounds a cited chunk's physical_page_num metadata in _chunk_corpus()."""
    from email.message import EmailMessage
    from uuid import uuid4

    from src.db.repository import create_source_record, resolve_or_create_thread, upsert_thread_messages
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment, parse_eml_bytes
    from src.qa.verifier import AnswerVerifier, CandidateAnswer, ReportedValue

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
    )
    embedder = BGEEmbedder(settings=settings)

    eml = EmailMessage()
    eml["Message-ID"] = f"<pnum-ground-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Audit <audit@example.com>"
    eml["Subject"] = "Physical Page Grounding"
    eml["Date"] = "Mon, 14 Dec 2026 09:00:00 +0000"
    eml.set_content("Confirm email and page number.")
    parsed = parse_eml_bytes(eml.as_bytes(), "pnum.eml")

    cid = uuid4()
    tid = None
    with get_connection(settings) as conn:
        try:
            tid = resolve_or_create_thread(conn, parsed)
            upsert_thread_messages(conn, tid, parsed.messages)
            att = ExtractedAttachment(
                filename="back_cover.pdf",
                content_type="application/pdf",
                raw_bytes=b"%PDF-1.4-pnum",
                sha256=("pnm" + uuid4().hex * 2)[:64],
                byte_size=13,
            )
            sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")
            embedder.index_chunks(
                conn,
                [
                    ChunkRecord(
                        chunk_id=cid,
                        thread_id=tid,
                        source_id=sid,
                        physical_page_num=25,
                        chunk_type="prose",
                        token_count=10,
                        content_text="Public contact: helpdesk@example.org",
                    )
                ],
                source_id=sid,
                thread_id=tid,
            )
            conn.commit()

            verifier = AnswerVerifier()
            ok_candidate = CandidateAnswer(
                question_text="What is the public contact email and physical PDF page number?",
                answer_text="The email is helpdesk@example.org on physical page 25.",
                is_supported=True,
                reported_values=[
                    ReportedValue(label="Email", raw_text="helpdesk@example.org", chunk_id=cid),
                    ReportedValue(
                        label="Physical PDF page number",
                        raw_text="25",
                        entity="back_cover.pdf",
                        chunk_id=cid,
                    ),
                ],
                cited_chunk_ids=[cid],
            )
            verified = verifier.verify(conn, ok_candidate, thread_id=tid, source_id=sid)
            assert verified.status == "VERIFIED"
            assert verified.verifier_checks.passed is True
            assert verified.verifier_checks.checks["verbatim_value_fidelity"] is True

            bad_candidate = CandidateAnswer(
                question_text="What is the public contact email and physical PDF page number?",
                answer_text="The email is helpdesk@example.org on physical page 26.",
                is_supported=True,
                reported_values=[
                    ReportedValue(label="Email", raw_text="helpdesk@example.org", chunk_id=cid),
                    ReportedValue(label="Physical PDF page number", raw_text="26", chunk_id=cid),
                ],
                cited_chunk_ids=[cid],
            )
            rejected = verifier.verify(conn, bad_candidate, thread_id=tid, source_id=sid)
            assert rejected.status == "UNSUPPORTED"
            assert rejected.verifier_checks.checks["verbatim_value_fidelity"] is False
        finally:
            if tid is not None:
                conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(tid),))
                conn.commit()





def test_split_table_is_one_citable_table_in_synthesis_prompt(tmp_path: Path) -> None:
    """Financial.pdf p200->p201: the two halves of a stitched table reached the model as two tables keyed by raw
    table_id. The model cited the table_id (not a chunk) or a nearby prose chunk, so verification failed, and it
    used only one half. Each logical table must be one entry with a citable alias that maps to a retrieved chunk."""
    from src.qa.retriever import ParentTableContext, RetrievalResult, RetrievedChunk
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import QAPipeline, _resolve_candidate_aliases

    sid, lid, t200, t201 = uuid4(), uuid4(), uuid4(), uuid4()
    half200 = ParentTableContext(table_id=t200, source_id=sid, physical_page_num=200, logical_table_id=lid, segment_order=1,
                                 markdown_text="| In m | 2025 |\n| --- | --- |\n| Equities | 633 |")
    half201 = ParentTableContext(table_id=t201, source_id=sid, physical_page_num=201, logical_table_id=lid, segment_order=2,
                                 markdown_text="| In m | 2025 |\n| --- | --- |\n| Other debtors | 36 |\n| Total | 6,583 |")
    prose = RetrievedChunk(chunk_id=uuid4(), chunk_type="prose", physical_page_num=200, content_text="Credit risk - Pool Re")
    row = RetrievedChunk(chunk_id=uuid4(), chunk_type="table_row_group", physical_page_num=201, parent_table_id=t201,
                         content_text="| Other debtors | 36 |", parent_table=half201)
    ret = RetrievalResult(query="q", chunks=[prose, row], parent_tables=[half201, half200])

    qa = QAPipeline(settings=Settings(local_only=True, data_dir=tmp_path))
    prompt = qa._build_bounded_prompt("List Pool Re's assets bearing credit risk", ret, ThreadResolution()).split("CONTEXT:", 1)[1]
    assert prompt.count("\"alias\": \"[T1]\"") == 1 and "[T2]" not in prompt
    tables = prompt.split("\"parent_tables\"", 1)[1]
    assert tables.index("Equities") < tables.index("Other debtors")  # halves joined in page order
    assert tables.count("| In m | 2025 |") == 1  # repeated continuation header dropped
    assert str(t200) not in prompt and str(t201) not in prompt

    alias = qa._build_chunk_alias_map(ret)
    cand = _resolve_candidate_aliases(
        {"cited_chunk_ids": ["T1", str(t200)], "reported_values": [{"label": "Equities", "raw_text": "633", "chunk_id": "[T1]"}]}, alias)
    assert cand["cited_chunk_ids"] == [str(row.chunk_id), str(row.chunk_id)]
    assert cand["reported_values"][0]["chunk_id"] == str(row.chunk_id)


def test_over_budget_prompt_keeps_the_joined_table_and_drops_low_ranked_chunks(tmp_path: Path) -> None:
    """Financial.pdf p200->p201 on the local model: the prompt went over budget and every table was dropped before
    any chunk, so the model saw only the p201 half while unrelated low-ranked prose stayed."""
    from src.qa.retriever import ParentTableContext, RetrievalResult, RetrievedChunk
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import QAPipeline

    sid, lid, t200, t201 = uuid4(), uuid4(), uuid4(), uuid4()
    half200 = ParentTableContext(table_id=t200, source_id=sid, physical_page_num=200, logical_table_id=lid, segment_order=1,
                                 markdown_text="| In m | 2025 |\n| --- | --- |\n| Equities | 633 |")
    half201 = ParentTableContext(table_id=t201, source_id=sid, physical_page_num=201, logical_table_id=lid, segment_order=2,
                                 markdown_text="| In m | 2025 |\n| --- | --- |\n| Other debtors | 36 |\n| Total | 6,583 |")
    top = RetrievedChunk(chunk_id=uuid4(), chunk_type="prose", physical_page_num=200, content_text="Credit risk - Pool Re")
    row = RetrievedChunk(chunk_id=uuid4(), chunk_type="table_row_group", physical_page_num=201, parent_table_id=t201,
                         content_text="[Section: Credit risk - Pool Re]\n| Other debtors | 36 |\n| Total | 6,583 |",
                         parent_table=half201)
    filler = [RetrievedChunk(chunk_id=uuid4(), chunk_type="prose", physical_page_num=10 + i,
                             content_text=f"unrelated page {10 + i} " + "lorem ipsum dolor " * 60) for i in range(4)]
    ret = RetrievalResult(query="q", chunks=[top, row, *filler], parent_tables=[half201, half200])

    qa = QAPipeline(settings=Settings(local_only=True, data_dir=tmp_path))
    full = qa._build_bounded_prompt("q", ret, ThreadResolution(), max_prompt_tokens=10**6)
    prompt = qa._build_bounded_prompt("q", ret, ThreadResolution(), max_prompt_tokens=1200)
    assert len(prompt) < len(full)
    assert "Equities" in prompt and "Other debtors" in prompt  # both halves of the joined table survive
    assert "Credit risk - Pool Re" in prompt and "unrelated page 13" not in prompt  # lowest rank goes first
    assert "[C1]" in prompt


def test_local_model_may_cite_aliases_not_invented_uuids(tmp_path: Path) -> None:
    """qwen3-vl on Ollama cited 'c1000000-0000-...' because the reply schema forced chunk ids to UUID format while
    the prompt names chunks C1/T2. The schema must allow the alias, which then maps to the real chunk."""
    from src.qa.retriever import RetrievalResult, RetrievedChunk
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import QAPipeline

    chunk = RetrievedChunk(chunk_id=uuid4(), chunk_type="prose", physical_page_num=164, content_text="Net pension asset 351")
    sent: list[dict[str, Any]] = []

    def _ollama(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        reply = {"question_text": "q", "answer_text": "351", "is_supported": True, "cited_chunk_ids": ["C1"],
                 "reported_values": [{"label": "Net pension asset", "raw_text": "351", "chunk_id": "C1"}]}
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}, "done_reason": "stop"})

    qa = QAPipeline(settings=Settings(local_only=True, data_dir=tmp_path),
                    http_client=httpx.Client(transport=httpx.MockTransport(_ollama)))
    cand = qa._try_ai_synthesize("q", RetrievalResult(query="q", chunks=[chunk]), ThreadResolution(),
                                 provider="ollama", model="m", source_id=None, conn=None)  # type: ignore[arg-type]
    assert '"uuid"' not in json.dumps(sent[0]["format"])
    assert cand is not None and cand.cited_chunk_ids == [chunk.chunk_id]
    assert cand.reported_values[0].chunk_id == chunk.chunk_id


def test_local_answer_budget_is_the_model_context_minus_its_reply(tmp_path: Path) -> None:
    from src.qa.retriever import RetrievalResult
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import QAPipeline

    seen: list[int] = []

    class _Stop(Exception):
        pass

    qa = QAPipeline(settings=Settings(local_only=True, data_dir=tmp_path, ollama_num_ctx=16384, ollama_num_predict=4096))

    def _record(*_a: Any, max_prompt_tokens: int, **_k: Any) -> str:
        seen.append(max_prompt_tokens)
        raise _Stop

    qa._build_bounded_prompt = _record  # type: ignore[method-assign]
    with pytest.raises(_Stop):
        qa._try_ai_synthesize("q", RetrievalResult(query="q"), ThreadResolution(), provider="ollama",
                              model="m", source_id=None, conn=None)  # type: ignore[arg-type]
    assert seen == [16384 - 4096]


def test_value_chunk_left_out_of_cited_list_still_counts_as_cited(tmp_path: Path) -> None:
    """Q10 on the local model: the Royal Household's £0.5m cited the p164 chunk that prints it, but the model left
    that chunk out of cited_chunk_ids, so the value failed as reported_value_missing_chunk."""
    from src.db.repository import create_source_record, resolve_or_create_thread, upsert_thread_messages
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment
    from src.qa.verifier import AnswerVerifier, CandidateAnswer, ReportedValue

    settings = Settings(local_only=True, data_dir=tmp_path, raw_attachments_dir=tmp_path / "raw",
                        quarantine_dir=tmp_path / "quarantine")
    eml = EmailMessage()
    eml["Message-ID"] = f"<rh-cited-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Audit <audit@example.com>"
    eml["Subject"] = "Pension composition"
    eml["Date"] = "Mon, 14 Dec 2026 09:00:00 +0000"
    eml.set_content("Explain the net pension asset.")
    parsed = parse_eml_bytes(eml.as_bytes(), "rh.eml")

    sofp, rh, stray = uuid4(), uuid4(), uuid4()
    tid = None
    with get_connection(settings) as conn:
        try:
            tid = resolve_or_create_thread(conn, parsed)
            upsert_thread_messages(conn, tid, parsed.messages)
            att = ExtractedAttachment(filename="accounts.pdf", content_type="application/pdf", raw_bytes=b"%PDF-1.4-rh",
                                      sha256=("rhc" + uuid4().hex * 2)[:64], byte_size=11)
            sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")
            BGEEmbedder(settings=settings).index_chunks(conn, [
                ChunkRecord(chunk_id=sofp, thread_id=tid, source_id=sid, physical_page_num=144, chunk_type="prose",
                            token_count=8, content_text="Net pension asset 351 (2023-24: 331)"),
                ChunkRecord(chunk_id=rh, thread_id=tid, source_id=sid, physical_page_num=164, chunk_type="prose",
                            token_count=12, content_text="The Royal Household ... is a net asset of £0.5m "
                                                         "(2023-24: net asset of £0.5m)."),
            ], source_id=sid, thread_id=tid)
            conn.commit()

            def _cand(values: list[ReportedValue]) -> CandidateAnswer:
                return CandidateAnswer(question_text="q", answer_text="Net pension asset £351m; Royal Household £0.5m.",
                                       is_supported=True, reported_values=values, cited_chunk_ids=[sofp])

            ok = AnswerVerifier().verify(conn, _cand([
                ReportedValue(label="Net pension asset", raw_text="351", chunk_id=sofp),
                ReportedValue(label="Royal Household net asset", raw_text="£0.5m", chunk_id=rh),
            ]), thread_id=tid, source_id=sid)
            assert ok.status == "VERIFIED", ok.verifier_checks.failure_reasons
            assert set(ok.cited_chunk_ids) == {sofp, rh}  # the value's chunk is now listed as evidence

            # still strict: a value not printed in its chunk, or a chunk that does not exist, fails
            bad = AnswerVerifier().verify(conn, _cand([
                ReportedValue(label="Royal Household net asset", raw_text="£0.7m", chunk_id=rh),
            ]), thread_id=tid, source_id=sid)
            assert bad.status == "UNSUPPORTED"
            assert any(f.startswith("reported_value_not_verbatim") for f in bad.verifier_checks.failure_reasons)
            gone = AnswerVerifier().verify(conn, _cand([
                ReportedValue(label="Royal Household net asset", raw_text="£0.5m", chunk_id=stray),
            ]), thread_id=tid, source_id=sid)
            assert gone.status == "UNSUPPORTED"
            assert any(f.startswith("cited_chunks_not_found_in_db") for f in gone.verifier_checks.failure_reasons)
        finally:
            if tid is not None:
                conn.execute("DELETE FROM threads WHERE thread_id = %s", (str(tid),))
                conn.commit()


def test_list_answer_verbatim_when_each_item_is_in_chunk() -> None:
    from src.qa.verifier import _value_verbatim_in

    outline = "Figure 12\n- Quarterly risk note\n  - Fiscal Risk Group\n  - Strategy & Delivery Forum\n  - People Committee"
    assert _value_verbatim_in(outline, "Fiscal Risk Group, People Committee, and Strategy & Delivery Forum")
    assert _value_verbatim_in(outline, "Fiscal Risk Group; People Committee")
    # one invented item still fails
    assert not _value_verbatim_in(outline, "Fiscal Risk Group, Audit Committee")
    # numeric lists stay strict: comma-split must not verify '1,234' from loose digits
    assert not _value_verbatim_in("values 1 and 234", "1,234")
    assert not _value_verbatim_in("rows: 12 and 7", "12, 7")


def test_page_margin_text_keeps_only_header_and_footer_units() -> None:
    from src.qa.verifier import _page_margin_text

    def u(text: str, y0: float, y1: float, space: str = "norm_1000", height: float = 3300.0) -> dict:
        return {"content_text": text, "bbox_json": {"x0": 0, "x1": 10, "y0": y0, "y1": y1, "coord_space": space, "height": height}}

    units = [
        u("Accountability Report", 14, 28),
        u("HM Treasury Annual Report & Accounts 2024-25", 971, 982),
        u("Body text about Treasury Board", 300, 320),
        u("Footer in pixels", 3200, 3240, space="image_px"),
        u("Pixel body", 1500, 1560, space="image_px"),
        {"content_text": "no box", "bbox_json": None},
    ]
    text = _page_margin_text(units)
    assert "Accountability Report" in text and "HM Treasury Annual Report" in text and "Footer in pixels" in text
    assert "Body text" not in text and "Pixel body" not in text and "no box" not in text


def test_same_page_figure_joins_results_when_its_caption_matches(tmp_path: Path) -> None:
    """A diagram's box labels rarely repeat the question's words; its caption on the same page does."""
    from src.indexing.chunker import ChunkRecord
    from src.indexing.embedder import BGEEmbedder
    from src.intake.email_parser import ExtractedAttachment

    settings = Settings(
        local_only=True,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
        extraction_cache_dir=tmp_path / "cache",
    )
    apply_schema(settings=settings)
    embedder = BGEEmbedder(settings=settings)

    eml = EmailMessage()
    eml["Message-ID"] = f"<figure-page-{uuid4().hex[:8]}@example.com>"
    eml["From"] = "Ops <ops@example.com>"
    eml["To"] = "Fin <fin@example.com>"
    eml["Subject"] = "Annual report review"
    eml["Date"] = "Sat, 12 Dec 2026 11:00:00 +0000"
    eml.set_content("Please review the annual report.")
    parsed = parse_eml_bytes(eml.as_bytes(), "fig.eml")

    caption_id, figure_id = uuid4(), uuid4()
    with get_connection(settings) as conn:
        tid = resolve_or_create_thread(conn, parsed)
        upsert_thread_messages(conn, tid, parsed.messages)
        att = ExtractedAttachment(
            filename="annual_report.pdf",
            content_type="application/pdf",
            raw_bytes=b"%PDF-1.4-fig",
            sha256=("fig" + uuid4().hex * 2)[:64],
            byte_size=12,
        )
        sid = create_source_record(conn, thread=parsed, attachment=att, thread_id=tid, status="indexed")
        chunks = [
            ChunkRecord(
                chunk_id=uuid4(), thread_id=tid, source_id=sid, physical_page_num=10 + i, chunk_type="prose",
                token_count=25,
                content_text=f"Levies and fines policy note {i}: the regulator reviews levies and fines each quarter.",
            )
            for i in range(40)
        ]
        # an earlier page full of small figure tiles must not use up the extra slots
        chunks += [
            ChunkRecord(
                chunk_id=uuid4(), thread_id=tid, source_id=sid, physical_page_num=2, chunk_type="figure",
                token_count=6, content_text=f"[Figure]\n{i}.{i}% growth",
            )
            for i in range(8)
        ]
        chunks.append(
            ChunkRecord(
                chunk_id=uuid4(), thread_id=tid, source_id=sid, physical_page_num=2, chunk_type="prose",
                token_count=10, content_text="At a glance: levies and fines summary for the year.",
            )
        )
        chunks += [
            ChunkRecord(
                chunk_id=caption_id, thread_id=tid, source_id=sid, physical_page_num=5, chunk_type="prose",
                token_count=12, content_text="Figure 3: where levies and fines go. Trust Statement.",
            ),
            ChunkRecord(
                chunk_id=figure_id, thread_id=tid, source_id=sid, physical_page_num=5, chunk_type="figure",
                token_count=30,
                content_text="[Figure]\n- Regulator A\n- Regulator B\nLinks:\n- Regulator A -> Central Office\n"
                "- Regulator B -> Central Office\n- Central Office -> National Fund",
            ),
        ]
        embedder.index_chunks(conn, chunks, source_id=sid, thread_id=tid)
        conn.commit()

        retriever = HybridRetriever(settings=settings, embedder=embedder)
        query = "In Figure 3 of the Trust Statement, where do the levies and fines go?"
        first_stage = {
            str(r["chunk_id"])
            for fn in (retriever._dense_search, retriever._tsvector_search, retriever._trgm_search)
            for r in fn(conn, query, "c.thread_id = %s", [str(tid)], limit=20)
        }
        assert str(figure_id) not in first_stage  # the figure itself does not match the question
        result = retriever.retrieve(conn, query, thread_id=tid, top_k=8, use_reranker=False)
        got = [c.chunk_id for c in result.chunks]
        assert caption_id in got and figure_id in got


def test_period_from_page_label_satisfies_strict_period_check() -> None:
    from src.qa.verifier import _period_matches_corpus

    labelled = (
        "Figure 14\nPeriod source: HM Treasury Annual Report & Accounts 2024–25\n"
        "- HM Treasury -> £354m [2024–25, period from page] (£252m 2023-24)"
    )
    assert _period_matches_corpus(labelled, "2024-25")
    # without the extraction label the current year is only implied: still rejected
    assert not _period_matches_corpus("- HM Treasury -> £354m (£252m 2023-24)", "2024-25")


def test_planned_search_results_are_appended_without_displacing_the_question_results() -> None:
    from src.qa.retriever import ParentTableContext, RetrievalResult, RetrievedChunk, merge_planned_retrievals

    sid = uuid4()

    def chunk(page: int, table: ParentTableContext | None = None) -> RetrievedChunk:
        return RetrievedChunk(chunk_id=uuid4(), source_id=sid, physical_page_num=page, chunk_type="prose",
                              content_text=f"page {page}", parent_table_id=table.table_id if table else None,
                              parent_table=table)

    def table(page: int, chars: int) -> ParentTableContext:
        return ParentTableContext(table_id=uuid4(), source_id=sid, physical_page_num=page, markdown_text="x" * chars)

    base_chunks = [chunk(49) for _ in range(8)]
    base = RetrievalResult(query="q", chunks=base_chunks)
    ledger_tbl, big_tbl = table(144, 2000), table(150, 5000)
    plan1 = RetrievalResult(query="figure", chunks=[base_chunks[0], chunk(48), chunk(48), chunk(48)])
    plan2 = RetrievalResult(query="ledger", chunks=[chunk(144, ledger_tbl), chunk(150, big_tbl), chunk(152)],
                            parent_tables=[ledger_tbl, big_tbl])

    merged = merge_planned_retrievals(base, [plan1, plan2], per_query=2, max_table_chars=6000)
    pages = [c.physical_page_num for c in merged.chunks]
    # the question's own top 4 lead; then each planned search's top 2 new chunks; then the rest of the question's
    # results - so a prompt trimmed from the end drops the question's weakest hits before the planned evidence
    assert merged.chunks[:4] == base_chunks[:4] and merged.chunks[8:] == base_chunks[4:]
    assert pages[4:8] == [48, 48, 144, 150]
    assert [t.physical_page_num for t in merged.parent_tables] == [144]  # second table would exceed the budget


def test_value_found_only_as_a_chart_estimate_is_not_an_exact_value() -> None:
    from src.qa.verifier import _only_as_estimate

    chart = "| 2023-24 | Assets | ~25000 |\n| 2024-25 | Liabilities | ~-200,000 |"
    assert _only_as_estimate(chart, "25000") and _only_as_estimate(chart, "25,000")
    assert _only_as_estimate(chart, "-200000")
    assert not _only_as_estimate(chart, "~25000")  # the answer itself marks it as an estimate
    assert not _only_as_estimate(chart + "\nTotal assets 25,000 printed", "25000")  # also printed exactly
    assert not _only_as_estimate("| Total assets | 28,873 |", "28,873")
    assert not _only_as_estimate(chart, "2500")  # a different number is not matched inside ~25000


def test_search_planner_uses_ollama_when_offline(tmp_path: Path) -> None:
    seen: list[dict] = []

    def ollama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"path": request.url.path, "body": body})
        queries = ["Figure 2 Group total assets", "Statement of Financial Position balance sheet total assets"]
        return httpx.Response(200, json={"message": {"content": json.dumps({"queries": queries})},
                                         "prompt_eval_count": 120, "eval_count": 30, "done_reason": "stop"})

    cfg = Settings(local_only=True, ollama_base_url="http://ollama.test:11434", data_dir=tmp_path)
    qa = QAPipeline(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(ollama)))
    plan = qa._plan_searches("Compare Figure 2 total assets with the financial statements.", source_id=None, conn=None)
    assert plan == ["Figure 2 Group total assets", "Statement of Financial Position balance sheet total assets"]
    assert seen[0]["path"] == "/api/chat" and seen[0]["body"]["format"]["properties"]["queries"]["type"] == "array"

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    qa_down = QAPipeline(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(down)))
    assert qa_down._plan_searches("Compare A with B.", source_id=None, conn=None) == []  # falls back to one search


def test_calculation_operand_parses_accounting_negatives_and_rejects_text_cleanly() -> None:
    from decimal import Decimal

    import pytest
    from pydantic import ValidationError

    from src.qa.calculator import CalculationOperand

    def op(v: object) -> CalculationOperand:
        return CalculationOperand(name="x", reported_value=v, raw_text=str(v))

    assert op("(354)").reported_value == Decimal("-354")
    assert op("£1,865").reported_value == Decimal("1865")
    assert op("−7").reported_value == Decimal("-7")
    assert op("15.1%").reported_value == Decimal("15.1") and op("-1.5 %").reported_value == Decimal("-1.5")
    for bad in ("28.9bn", "n/a", "about 30"):
        with pytest.raises(ValidationError):  # a ValueError the answer step's retry/fallback handles, not a crash
            op(bad)


def test_period_check_matches_chart_axis_dates() -> None:
    from src.qa.verifier import _period_matches_corpus

    corpus = "| 31-Mar-24 | HMT | 16.6% |\n| 31-Mar-25 | HMT | 15.1% |"
    assert _period_matches_corpus(corpus, "31 March 2025")
    assert _period_matches_corpus(corpus, "31 March 2024")
    assert not _period_matches_corpus(corpus, "31 March 2023")
    assert _period_matches_corpus("as at 31-Mar-2025", "31 March 2025")


def test_answer_rejected_only_for_a_label_gets_one_correction_round(tmp_path: Path) -> None:
    """Q10: the model tagged the Royal Household's £0.5m '2024-25' on a chunk printing no current year. The verifier
    stays strict; the model is told exactly which label to fix and the corrected answer is checked again."""
    from types import SimpleNamespace

    from src.qa.retriever import RetrievalResult, RetrievedChunk
    from src.qa.thread_resolver import ThreadResolution
    from src.qa.verifier import CandidateAnswer, QAPipeline, ReportedValue, _label_correction

    cid = uuid4()
    labelled = CandidateAnswer(question_text="q", answer_text="Royal Household £0.5m",
                               reported_values=[ReportedValue(label="Royal Household", raw_text="£0.5m",
                                                              period="2024-25", chunk_id=cid)],
                               cited_chunk_ids=[cid])
    fixed = labelled.model_copy(update={"reported_values": [labelled.reported_values[0].model_copy(update={"period": None})]})
    reason = f"period_mismatch:2024-25_not_in_{cid}"

    note = _label_correction(labelled, [reason], {"C1": str(cid)})
    assert note is not None and "cites [C1], which does not print the period '2024-25'" in note
    assert str(cid) not in note  # the model sees its alias, not the id
    assert _label_correction(labelled, [reason, "reported_value_not_verbatim:x=1"], {"C1": str(cid)}) is None
    # a real figure cited to garbled OCR text ("fll8m"): ask for the source that prints it, then re-check strictly
    wrong_src = _label_correction(labelled, [reason, "reported_value_not_verbatim:Royal Household=£0.5m"],
                                  {"C1": str(cid)})
    assert wrong_src is not None and "does not print '£0.5m' verbatim" in wrong_src
    # arithmetic and missing evidence are never sent back
    assert _label_correction(labelled, [reason, "ast_math_failed:bad"], {"C1": str(cid)}) is None
    assert _label_correction(labelled, ["missing_or_insufficient_evidence"], {"C1": str(cid)}) is None

    qa = QAPipeline(settings=Settings(local_only=True, data_dir=tmp_path))
    retrieval = RetrievalResult(query="q", chunks=[RetrievedChunk(chunk_id=cid, chunk_type="prose", content_text="x")])
    calls: list[str | None] = []

    def _synth(*_a, correction=None, **_k):  # noqa: ANN001, ANN202
        calls.append(correction)
        return fixed if correction else labelled

    def _verify(_conn, cand, **_k):  # noqa: ANN001, ANN202
        bad = cand.reported_values[0].period is not None
        return SimpleNamespace(status="UNSUPPORTED" if bad else "VERIFIED",
                               verifier_checks=SimpleNamespace(failure_reasons=[reason] if bad else []))

    qa.retrieve_for_question = lambda *_a, **_k: retrieval  # type: ignore[method-assign]
    qa._synthesize = _synth  # type: ignore[method-assign]
    qa.verifier.verify = _verify  # type: ignore[method-assign]
    out = qa.answer_question(None, "q", resolution=ThreadResolution(), persist=False)  # type: ignore[arg-type]
    assert out.status == "VERIFIED" and len(calls) == 2 and calls[1]

    # a still-wrong correction leaves the first answer and its reasons in place
    qa._synthesize = lambda *_a, **_k: labelled  # type: ignore[method-assign]
    out = qa.answer_question(None, "q", resolution=ThreadResolution(), persist=False)  # type: ignore[arg-type]
    assert out.status == "UNSUPPORTED" and out.verifier_checks.failure_reasons == [reason]
