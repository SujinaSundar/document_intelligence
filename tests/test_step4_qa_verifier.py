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

    # 4. Disallowed AST constructs rejected (calls, power, imports)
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
