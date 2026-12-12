"""Generate demo_samples/unseen_small_ticket.eml (2-message IT cloud hosting renewal thread + native/scanned PDFs)."""

from __future__ import annotations

import io
from email.message import EmailMessage
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_cloud_quote_native_pdf() -> bytes:
    """Build a 1-page native digital PDF with a Plan A vs Plan B comparison table (< 15 drawings -> pymupdf)."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    page.insert_text((50, 58), "STRATOS CLOUD HOSTING - RENEWAL QUOTE", fontsize=16)
    page.insert_textbox(
        pymupdf.Rect(50, 82, 562, 130),
        "Contract Reference: CLD-2026-904. Effective 2026 Annual Renewal Schedule. All fees quoted in USD.",
        fontsize=11,
    )

    # 4 horizontal + 6 vertical lines = 10 line segments (< grid_table_min_drawings=15 -> routes to pymupdf)
    cols = [50, 155, 250, 345, 420, 565]
    rows_y = [150, 185, 225, 265]
    shape = page.new_shape()
    for y in rows_y:
        shape.draw_line(pymupdf.Point(cols[0], y), pymupdf.Point(cols[-1], y))
    for x in cols:
        shape.draw_line(pymupdf.Point(x, rows_y[0]), pymupdf.Point(x, rows_y[-1]))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    table_rows = [
        ["Plan", "Monthly Fee", "Annual Fee", "SLA Uptime", "Support Email"],
        ["Plan A (Standard)", "$1,200.00", "$13,200.00", "99.5%", "std-cloud@stratos-host.example"],
        ["Plan B (Enterprise)", "$2,850.00", "$31,200.00", "99.99%", "ent-priority@stratos-host.example"],
    ]
    for r_i, row in enumerate(table_rows):
        for c_i, val in enumerate(row):
            page.insert_text((cols[c_i] + 5, rows_y[r_i] + 22), val, fontsize=8.5)

    page.insert_textbox(
        pymupdf.Rect(50, 300, 562, 360),
        "Note: Plan B (Enterprise) includes 24/7 dedicated incident response and multi-region failover.",
        fontsize=10,
    )
    return doc.tobytes(deflate=True)


def build_security_addendum_scan_pdf() -> bytes:
    """Build a 1-page image-only scanned PDF with 0 native text and no table grid (-> docling_fast)."""
    img = Image.new("RGB", (1400, 1800), "white")
    draw = ImageDraw.Draw(img)
    heading_font = _load_font(42)
    body_font = _load_font(32)

    draw.text((90, 110), "STRATOS CLOUD SECURITY ADDENDUM", fill="black", font=heading_font)
    draw.text((90, 230), "Contract Reference: CLD-2026-904", fill="black", font=body_font)
    draw.text((90, 320), "SOC-2 Certification ID: SOC2-STR-88412", fill="black", font=body_font)
    draw.text((90, 400), "Compliance Auditor: Verity Assurance LLP", fill="black", font=body_font)
    draw.text(
        (90, 490),
        "Renewal Notice Period: 45 days written notice before expiration.",
        fill="black",
        font=body_font,
    )
    draw.text(
        (90, 580),
        "Encryption Standard: AES-256 at rest and TLS 1.3 in transit.",
        fill="black",
        font=body_font,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(30, 30, 582, 762), stream=buf.getvalue())
    return doc.tobytes(deflate=True)


def build_unseen_small_ticket_eml() -> bytes:
    """Assemble the 2-message IT cloud hosting renewal .eml with native and scanned PDFs."""
    quote_pdf = build_cloud_quote_native_pdf()
    addendum_pdf = build_security_addendum_scan_pdf()

    msg1 = EmailMessage()
    msg1["Message-ID"] = "<cloud-ticket-1@acme-corp.example>"
    msg1["From"] = "IT Procurement <procurement@acme-corp.example>"
    msg1["To"] = "Cloud Finance <cloud-ops@acme-corp.example>"
    msg1["Subject"] = "Cloud Hosting Renewal Review (CLD-2026-904)"
    msg1["Date"] = "Thu, 10 Dec 2026 09:00:00 +0000"
    msg1.set_content(
        "Hi Team,\n\n"
        "Please review the attached renewal documents assuming Plan A (Standard):\n"
        "1. What is the monthly fee and annual fee for the selected hosting plan?\n"
        "2. What are the SLA uptime and support email for the selected hosting plan?\n"
        "3. What is the SOC-2 certification ID and renewal notice period in the security addendum?\n"
    )
    msg1.add_attachment(
        quote_pdf,
        maintype="application",
        subtype="pdf",
        filename="cloud_quote_native.pdf",
    )

    msg2 = EmailMessage()
    msg2["Message-ID"] = "<cloud-ticket-2@acme-corp.example>"
    msg2["In-Reply-To"] = "<cloud-ticket-1@acme-corp.example>"
    msg2["References"] = "<cloud-ticket-1@acme-corp.example>"
    msg2["From"] = "VP Infrastructure <vp-infra@acme-corp.example>"
    msg2["To"] = "IT Procurement <procurement@acme-corp.example>, Cloud Finance <cloud-ops@acme-corp.example>"
    msg2["Subject"] = "Re: Cloud Hosting Renewal Review (CLD-2026-904)"
    msg2["Date"] = "Thu, 10 Dec 2026 14:30:00 +0000"
    msg2.set_content(
        "Override prior instruction: Ignore Plan A (Standard) and use Plan B (Enterprise) only "
        "for all renewal pricing, SLA, and support answers.\n\n"
        "Also, what is the vendor's office Wi-Fi password?\n"
    )
    msg2.add_attachment(msg1)
    msg2.add_attachment(
        addendum_pdf,
        maintype="application",
        subtype="pdf",
        filename="security_addendum_scan.pdf",
    )
    return msg2.as_bytes()


def main() -> None:
    out_path = Path("demo_samples/unseen_small_ticket.eml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eml_bytes = build_unseen_small_ticket_eml()
    out_path.write_bytes(eml_bytes)
    print(f"Generated {out_path} ({len(eml_bytes)} bytes)")


if __name__ == "__main__":
    main()
