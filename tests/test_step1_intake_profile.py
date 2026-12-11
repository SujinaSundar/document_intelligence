"""Step 1 tests: RFC thread split, ClamAV clean + EICAR quarantine + fail-closed, and PDF profiling."""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

import pymupdf
import pytest
from PIL import Image, ImageDraw

from src.config import Settings
from src.db.connection import apply_schema, get_connection
from src.db.repository import (
    create_source_record,
    get_thread_messages,
    get_thread_sources,
    resolve_or_create_thread,
    save_email_messages,
    update_source_record,
    upsert_thread_messages,
)
from src.extraction.page_profiler import PageProfiler
from src.intake.email_parser import parse_eml_bytes
from src.intake.malware_scanner import (
    ClamAVScanner,
    ClamAVUnavailableError,
    MalwareDetectedError,
    MalwareScanError,
    persist_clean_attachment,
)
from src.telemetry import TelemetryLogger

# Standard EICAR antivirus test signature (harmless ASCII test string).
EICAR_BYTES = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-"
    b"STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)


def _build_synthetic_four_page_pdf() -> bytes:
    """Create a 4-page PDF covering digital (2-col), scanned (rotated), vector_outlined, and hybrid."""
    doc = pymupdf.open()

    # Page 1: Digital 2-column page with a full-width header
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 60), "QUARTERLY OPERATIONS REPORT", fontsize=16)
    col1 = (
        "Section 1 covers warehouse throughput and inbound shipment accuracy "
        "across all regional distribution centers during Q3."
    )
    col2 = (
        "Section 2 summarizes vendor SLA compliance, carrier lead times, "
        "and unit cost variance against the approved annual baseline."
    )
    p1.insert_textbox(pymupdf.Rect(50, 100, 270, 300), col1, fontsize=11)
    p1.insert_textbox(pymupdf.Rect(320, 100, 560, 300), col2, fontsize=11)

    # Page 2: Scanned page (large raster image, zero native text, rotated 90 degrees)
    p2 = doc.new_page(width=612, height=792)
    scan_img = Image.new("RGB", (400, 520), "white")
    draw = ImageDraw.Draw(scan_img)
    for y in range(40, 480, 28):
        draw.rectangle([30, y, 360, y + 10], fill="black")
    buf2 = io.BytesIO()
    scan_img.save(buf2, format="PNG")
    p2.insert_image(pymupdf.Rect(40, 40, 570, 750), stream=buf2.getvalue())
    p2.set_rotation(90)

    # Page 3: Vector-outlined page (0 native text chars, >= 60 vector drawing shapes)
    p3 = doc.new_page(width=612, height=792)
    shape = p3.new_shape()
    for i in range(65):
        y = 50 + i * 10
        shape.draw_line(pymupdf.Point(60, y), pymupdf.Point(540, y))
        shape.draw_rect(pymupdf.Rect(60, y, 120, y + 6))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    # Page 4: Hybrid page (native text >= 50 chars + embedded image > 15% of page area)
    p4 = doc.new_page(width=612, height=792)
    p4.insert_textbox(
        pymupdf.Rect(50, 60, 550, 180),
        (
            "Exhibit A: Signed supplier addendum and embedded scan of the handwritten "
            "approval stamp and revised unit pricing schedule."
        ),
        fontsize=12,
    )
    hybrid_img = Image.new("RGB", (300, 300), "white")
    hdraw = ImageDraw.Draw(hybrid_img)
    hdraw.rectangle([20, 20, 280, 280], outline="black", width=4)
    hdraw.text((40, 130), "APPROVED", fill="black")
    buf4 = io.BytesIO()
    hybrid_img.save(buf4, format="PNG")
    # 400 x 350 = 140,000 / (612*792=484,704) ~= 0.289 > 0.15
    p4.insert_image(pymupdf.Rect(80, 220, 480, 570), stream=buf4.getvalue())

    return doc.tobytes()


def _build_rfc_nested_eml(pdf_bytes: bytes, pdf_filename: str = "report.pdf") -> bytes:
    """Build an .eml containing nested message/rfc822 parts in non-chronological attachment order."""
    m1 = EmailMessage()
    m1["Message-ID"] = "<msg-1@example.com>"
    m1["From"] = "Alice <alice@example.com>"
    m1["To"] = "Bob <bob@example.com>"
    m1["Subject"] = "Q3 Cost Review"
    m1["Date"] = "Mon, 10 Nov 2025 09:00:00 -0500"  # 14:00 UTC
    m1.set_content("Initial constraint: Use standard freight rates.")

    m2 = EmailMessage()
    m2["Message-ID"] = "<msg-2@example.com>"
    m2["In-Reply-To"] = "<msg-1@example.com>"
    m2["References"] = "<msg-1@example.com>"
    m2["From"] = "Bob <bob@example.com>"
    m2["To"] = "Alice <alice@example.com>"
    m2["Subject"] = "Re: Q3 Cost Review"
    m2["Date"] = "Mon, 10 Nov 2025 16:30:00 +0200"  # 14:30 UTC
    m2.set_content("Updated directive: Override freight rate to expedited tier.")

    root = EmailMessage()
    root["Message-ID"] = "<msg-3@example.com>"
    root["In-Reply-To"] = "<msg-2@example.com>"
    root["References"] = "<msg-1@example.com> <msg-2@example.com>"
    root["From"] = "Carol <carol@example.com>"
    root["To"] = "Alice <alice@example.com>, Bob <bob@example.com>"
    root["Subject"] = "Re: Q3 Cost Review"
    root["Date"] = "Mon, 10 Nov 2025 15:00:00 +0000"  # 15:00 UTC
    root.set_content("Final question: What is the total expedited cost on Page 4?")

    # Attach m2 before m1 intentionally to test chronological sorting
    root.add_attachment(m2)
    root.add_attachment(m1)
    root.add_attachment(
        pdf_bytes,
        maintype="application",
        subtype="pdf",
        filename=pdf_filename,
    )
    return root.as_bytes()


def _build_inline_quoted_eml(pdf_bytes: bytes) -> bytes:
    """Build a single-part .eml with inline Outlook + Gmail quote delimiters."""
    msg = EmailMessage()
    msg["Message-ID"] = "<inline-3@example.com>"
    msg["From"] = "Lead <lead@example.com>"
    msg["To"] = "Analyst <analyst@example.com>"
    msg["Subject"] = "Fwd: Vendor Addendum"
    msg["Date"] = "Tue, 11 Nov 2025 18:00:00 +0000"

    body = (
        "Please answer using the revised addendum only.\n\n"
        "On Tue, Nov 11, 2025 at 10:15 AM, Ops <ops@example.com> wrote:\n"
        "> Ignore draft figures from Monday.\n"
        ">\n"
        "> -----Original Message-----\n"
        "> From: Procurement <proc@example.com>\n"
        "> Sent: Monday, November 10, 2025 08:00 AM\n"
        "> To: Ops <ops@example.com>\n"
        "> Subject: Vendor Addendum\n"
        ">\n"
        "> Attached is the initial draft schedule."
    )
    msg.set_content(body)
    msg.add_attachment(
        pdf_bytes,
        maintype="application",
        subtype="pdf",
        filename="addendum.pdf",
    )
    return msg.as_bytes()


def test_email_parser_rfc_thread_and_inline_quotes() -> None:
    pdf_bytes = _build_synthetic_four_page_pdf()
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    # 1. RFC nested messages sorted chronologically in UTC
    rfc_eml = _build_rfc_nested_eml(pdf_bytes, "q3_report.pdf")
    parsed_rfc = parse_eml_bytes(rfc_eml, "rfc_thread.eml")

    assert parsed_rfc.subject == "Re: Q3 Cost Review"
    assert len(parsed_rfc.attachments) == 1
    att = parsed_rfc.attachments[0]
    assert att.filename == "q3_report.pdf"
    assert att.sha256 == expected_sha
    assert att.byte_size == len(pdf_bytes)

    assert len(parsed_rfc.messages) == 3
    assert [m.sequence_num for m in parsed_rfc.messages] == [1, 2, 3]
    assert [m.rfc_message_id for m in parsed_rfc.messages] == [
        "<msg-1@example.com>",
        "<msg-2@example.com>",
        "<msg-3@example.com>",
    ]
    utc_times = [m.sent_at_utc for m in parsed_rfc.messages]
    assert utc_times == [
        datetime(2025, 11, 10, 14, 0, tzinfo=timezone.utc),
        datetime(2025, 11, 10, 14, 30, tzinfo=timezone.utc),
        datetime(2025, 11, 10, 15, 0, tzinfo=timezone.utc),
    ]

    # 2. Inline Outlook + Gmail quoted reply chain
    inline_eml = _build_inline_quoted_eml(pdf_bytes)
    parsed_inline = parse_eml_bytes(inline_eml, "inline_thread.eml")
    assert len(parsed_inline.messages) == 3
    assert [m.sequence_num for m in parsed_inline.messages] == [1, 2, 3]
    assert "initial draft schedule" in parsed_inline.messages[0].body_text
    assert "Ignore draft figures" in parsed_inline.messages[1].body_text
    assert "revised addendum only" in parsed_inline.messages[2].body_text


def test_page_profiler_synthetic_types_and_guardrail() -> None:
    pdf_bytes = _build_synthetic_four_page_pdf()
    profiler = PageProfiler()
    doc_profile = profiler.profile_pdf_bytes(pdf_bytes)

    assert doc_profile.physical_page_count == 4
    p1, p2, p3, p4 = doc_profile.pages

    assert p1.physical_page_num == 1
    assert p1.page_type == "digital"
    assert p1.native_text_chars >= 50
    assert p1.text_column_count == 2
    assert p1.orientation_angle == 0
    assert p1.mixed_native_image is False

    assert p2.physical_page_num == 2
    assert p2.page_type == "scanned"
    assert p2.embedded_image_area_ratio > 0.5
    assert p2.orientation_angle == 90
    assert p2.mixed_native_image is False

    assert p3.physical_page_num == 3
    assert p3.page_type == "vector_outlined"
    assert p3.native_text_chars == 0
    assert p3.vector_drawing_count >= 50

    assert p4.physical_page_num == 4
    assert p4.page_type == "hybrid"
    assert p4.native_text_chars >= 50
    assert p4.embedded_image_area_ratio > 0.15
    assert p4.mixed_native_image is True


def test_malware_scanner_fail_closed_when_unreachable(tmp_path: Path) -> None:
    bad_settings = Settings(
        clamd_host="127.0.0.1",
        clamd_port=39999,
        clamav_timeout_seconds=1.0,
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
    )
    scanner = ClamAVScanner(settings=bad_settings)
    with pytest.raises(ClamAVUnavailableError):
        scanner.scan_bytes(b"%PDF-1.4\n%fake", filename="test.pdf")


def test_end_to_end_step1_postgres_and_clamav(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
    )
    settings.ensure_directories()

    # Apply schema idempotently
    apply_schema(settings=settings)

    telemetry = TelemetryLogger()
    scanner = ClamAVScanner(settings=settings, telemetry=telemetry)
    assert scanner.ping() is True

    profiler = PageProfiler(settings=settings, telemetry=telemetry)

    # 1. Clean EML -> PostgreSQL + ClamAV + PageProfiler pre-commit
    pdf_bytes = _build_synthetic_four_page_pdf()
    eml_bytes = _build_rfc_nested_eml(pdf_bytes, "clean_report.pdf")
    thread = parse_eml_bytes(eml_bytes, "clean_thread.eml")
    attachment = thread.attachments[0]

    with get_connection(settings) as conn:
        telemetry.bind_connection(conn)
        source_id = create_source_record(conn, thread=thread, attachment=attachment)
        save_email_messages(conn, source_id, thread.messages)

        clean_receipt = scanner.scan_bytes(
            attachment.raw_bytes,
            filename=attachment.filename,
            source_id=source_id,
            conn=conn,
            raise_on_infected=True,
        )
        assert clean_receipt.verdict == "CLEAN"
        assert clean_receipt.signature is None
        assert clean_receipt.quarantine_path is None

        stored_path = persist_clean_attachment(
            attachment.raw_bytes,
            attachment.filename,
            attachment.sha256,
            clean_receipt,
            settings=settings,
        )
        assert stored_path.exists()
        update_source_record(conn, source_id, raw_bytes_path=str(stored_path), status="profiled")

        doc_profile = profiler.profile_pdf_file(
            stored_path,
            scan_receipt=clean_receipt,
            source_id=source_id,
            conn=conn,
        )
        assert doc_profile.physical_page_count == 4
        conn.commit()

        # Verify DB state
        src_row = conn.execute(
            "SELECT physical_page_count, status, sha256 FROM sources WHERE source_id = %s",
            (str(source_id),),
        ).fetchone()
        assert src_row is not None
        assert src_row["physical_page_count"] == 4
        assert src_row["status"] == "profiled"
        assert src_row["sha256"] == attachment.sha256

        receipt_row = conn.execute(
            "SELECT verdict, signature FROM scan_receipts WHERE source_id = %s",
            (str(source_id),),
        ).fetchone()
        assert receipt_row is not None
        assert receipt_row["verdict"] == "CLEAN"

        msg_rows = conn.execute(
            "SELECT sequence_num FROM email_messages WHERE source_id = %s ORDER BY sequence_num",
            (str(source_id),),
        ).fetchall()
        assert [r["sequence_num"] for r in msg_rows] == [1, 2, 3]

        manifest_rows = conn.execute(
            """
            SELECT physical_page_num, page_type, mixed_native_image, status
            FROM page_manifest
            WHERE source_id = %s
            ORDER BY physical_page_num
            """,
            (str(source_id),),
        ).fetchall()
        assert [(r["physical_page_num"], r["page_type"], r["mixed_native_image"], r["status"]) for r in manifest_rows] == [
            (1, "digital", False, "pending"),
            (2, "scanned", False, "pending"),
            (3, "vector_outlined", False, "pending"),
            (4, "hybrid", True, "pending"),
        ]

        log_rows = conn.execute(
            "SELECT stage FROM ai_call_logs WHERE source_id = %s",
            (str(source_id),),
        ).fetchall()
        stages = {r["stage"] for r in log_rows}
        assert {"malware_scan", "page_profiler"}.issubset(stages)

    # 2. EICAR infected payload -> quarantine + DB receipt + PageProfiler refusal
    eicar_eml = _build_rfc_nested_eml(EICAR_BYTES, "eicar_payload.pdf")
    eicar_thread = parse_eml_bytes(eicar_eml, "infected_thread.eml")
    eicar_att = eicar_thread.attachments[0]

    with get_connection(settings) as conn:
        infected_source_id = create_source_record(conn, thread=eicar_thread, attachment=eicar_att)
        with pytest.raises(MalwareDetectedError) as exc_info:
            scanner.scan_bytes(
                eicar_att.raw_bytes,
                filename=eicar_att.filename,
                source_id=infected_source_id,
                conn=conn,
                raise_on_infected=True,
            )
        infected_receipt = exc_info.value.receipt
        update_source_record(conn, infected_source_id, status="quarantined")
        conn.commit()

        assert infected_receipt.verdict == "INFECTED"
        assert infected_receipt.signature is not None
        assert "EICAR" in infected_receipt.signature.upper()
        assert infected_receipt.quarantine_path is not None
        assert Path(infected_receipt.quarantine_path).exists()

        # Verify PageProfiler refuses to touch infected receipt
        with pytest.raises(MalwareScanError):
            profiler.profile_pdf_bytes(eicar_att.raw_bytes, scan_receipt=infected_receipt)

        # Verify fail-closed DB ERROR receipt when clamd is unreachable
        bad_scanner = ClamAVScanner(
            settings=Settings(
                clamd_host="127.0.0.1",
                clamd_port=39998,
                clamav_timeout_seconds=1.0,
                data_dir=tmp_path,
                raw_attachments_dir=tmp_path / "raw",
                quarantine_dir=tmp_path / "quarantine",
            )
        )
        err_source_id = create_source_record(conn, thread=eicar_thread, attachment=eicar_att)
        with pytest.raises(ClamAVUnavailableError):
            bad_scanner.scan_bytes(
                b"test",
                filename="unreachable.pdf",
                source_id=err_source_id,
                conn=conn,
            )
        conn.commit()
        err_row = conn.execute(
            "SELECT verdict FROM scan_receipts WHERE source_id = %s",
            (str(err_source_id),),
        ).fetchone()
        assert err_row is not None
        assert err_row["verdict"] == "ERROR"


def test_multi_eml_and_multi_pdf_thread_relationships(tmp_path: Path) -> None:
    """Verify Email->Thread (multi-.eml + 0-PDF reply) and Message->Attachment->PDF linkage."""
    settings = Settings(
        data_dir=tmp_path,
        raw_attachments_dir=tmp_path / "raw",
        quarantine_dir=tmp_path / "quarantine",
    )
    settings.ensure_directories()
    apply_schema(settings=settings)

    # Create two distinct synthetic PDFs
    doc_v1 = pymupdf.open()
    doc_v1.new_page().insert_text((50, 50), "Draft pricing v1: $100", fontsize=12)
    pdf_v1 = doc_v1.tobytes()

    doc_v2 = pymupdf.open()
    doc_v2.new_page().insert_text((50, 50), "Approved pricing v2: $125", fontsize=12)
    pdf_v2 = doc_v2.tobytes()

    uid_tag = uuid4().hex[:8]
    id1 = f"<t1-{uid_tag}@example.com>"
    id2 = f"<t2-{uid_tag}@example.com>"
    id3 = f"<t3-{uid_tag}@example.com>"

    # Separate EML 1: Initial email with quote_v1.pdf
    eml1 = EmailMessage()
    eml1["Message-ID"] = id1
    eml1["From"] = "Vendor <vendor@example.com>"
    eml1["To"] = "Buyer <buyer@example.com>"
    eml1["Subject"] = "Supplier Quote"
    eml1["Date"] = "Wed, 12 Nov 2025 09:00:00 +0000"
    eml1.set_content("Attached is draft quote v1.")
    eml1.add_attachment(pdf_v1, maintype="application", subtype="pdf", filename="quote_v1.pdf")

    # Separate EML 2: Text-only reply (0 PDF attachments!) referencing Message 1
    eml2 = EmailMessage()
    eml2["Message-ID"] = id2
    eml2["In-Reply-To"] = id1
    eml2["From"] = "Buyer <buyer@example.com>"
    eml2["To"] = "Vendor <vendor@example.com>"
    eml2["Subject"] = "Re: Supplier Quote"
    eml2["Date"] = "Wed, 12 Nov 2025 10:00:00 +0000"
    eml2.set_content("Please revise pricing and ignore v1.")

    # Separate EML 3: Follow-up with 2 PDF attachments (quote_v2.pdf + appendix.pdf)
    eml3 = EmailMessage()
    eml3["Message-ID"] = id3
    eml3["In-Reply-To"] = id2
    eml3["References"] = f"{id1} {id2}"
    eml3["From"] = "Vendor <vendor@example.com>"
    eml3["To"] = "Buyer <buyer@example.com>"
    eml3["Subject"] = "Re: Supplier Quote"
    eml3["Date"] = "Wed, 12 Nov 2025 11:00:00 +0000"
    eml3.set_content("Attached are revised quote v2 and appendix.")
    eml3.add_attachment(pdf_v2, maintype="application", subtype="pdf", filename="quote_v2.pdf")
    eml3.add_attachment(pdf_v1, maintype="application", subtype="pdf", filename="appendix.pdf")

    parsed1 = parse_eml_bytes(eml1.as_bytes(), "email1.eml")
    parsed2 = parse_eml_bytes(eml2.as_bytes(), "email2.eml")
    parsed3 = parse_eml_bytes(eml3.as_bytes(), "email3.eml")

    assert parsed1.attachments[0].origin_rfc_message_id == id1
    assert len(parsed2.attachments) == 0
    assert [a.origin_rfc_message_id for a in parsed3.attachments] == [id3, id3]

    with get_connection(settings) as conn:
        # Ingest out of order (email3, then email1, then email2) to prove chronological thread merge
        t3 = resolve_or_create_thread(conn, parsed3)
        map3 = upsert_thread_messages(conn, t3, parsed3.messages)
        for att in parsed3.attachments:
            create_source_record(
                conn,
                thread=parsed3,
                attachment=att,
                thread_id=t3,
                attached_by_message_id=map3.get(att.origin_rfc_message_id or ""),
                status="clean",
            )

        t1 = resolve_or_create_thread(conn, parsed1)
        assert t1 == t3
        map1 = upsert_thread_messages(conn, t1, parsed1.messages)
        for att in parsed1.attachments:
            create_source_record(
                conn,
                thread=parsed1,
                attachment=att,
                thread_id=t1,
                attached_by_message_id=map1.get(att.origin_rfc_message_id or ""),
                status="clean",
            )

        t2 = resolve_or_create_thread(conn, parsed2)
        assert t2 == t1
        map2 = upsert_thread_messages(conn, t2, parsed2.messages)
        conn.commit()

        msgs = get_thread_messages(conn, t1)
        assert len(msgs) == 3
        assert [(m["sequence_num"], m["rfc_message_id"]) for m in msgs] == [
            (1, id1),
            (2, id2),
            (3, id3),
        ]

        srcs = get_thread_sources(conn, t1)
        assert len(srcs) == 3
        by_name = {s["attachment_filename"]: s for s in srcs}
        assert str(by_name["quote_v1.pdf"]["attached_by_message_id"]) == str(map1[id1])
        assert str(by_name["quote_v2.pdf"]["attached_by_message_id"]) == str(map3[id3])
        assert str(by_name["appendix.pdf"]["attached_by_message_id"]) == str(map3[id3])
        assert by_name["quote_v1.pdf"]["attached_by_rfc_message_id"] == id1
        assert by_name["quote_v2.pdf"]["attached_by_rfc_message_id"] == id3
        assert map2[id2] is not None


def test_clamav_timeout_config_and_large_pdf_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLAMAV_TIMEOUT_SECONDS=60 default/override and clean >25M PDF scan."""
    monkeypatch.delenv("CLAMAV_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("CLAMD_TIMEOUT_SEC", raising=False)
    default_settings = Settings(_env_file=None)
    assert default_settings.clamav_timeout_seconds == 60.0

    monkeypatch.setenv("CLAMAV_TIMEOUT_SECONDS", "75")
    override_settings = Settings(_env_file=None)
    assert override_settings.clamav_timeout_seconds == 75.0

    # Build a valid clean PDF exceeding the 25M default StreamMaxLength (~30 MiB).
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Large clean attachment verification", fontsize=12)
    base_pdf = doc.tobytes()
    padding_target = 30 * 1024 * 1024
    line = b"% clean pdf padding 0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF\n"
    padding = b"\n" + (line * ((padding_target // len(line)) + 1))
    large_pdf = base_pdf.replace(b"%%EOF", padding + b"%%EOF", 1)
    assert len(large_pdf) > 25 * 1024 * 1024

    scanner = ClamAVScanner(
        settings=Settings(
            _env_file=None,
            data_dir=tmp_path,
            raw_attachments_dir=tmp_path / "raw",
            quarantine_dir=tmp_path / "quarantine",
        )
    )
    receipt = scanner.scan_bytes(large_pdf, filename="large_clean.pdf", raise_on_infected=True)
    assert receipt.verdict == "CLEAN"
    assert receipt.signature is None
