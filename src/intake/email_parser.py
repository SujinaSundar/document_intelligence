"""R01: Arbitrary .eml reply-chain splitter (RFC headers + quote delimiters) and PDF extractor."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field

# Patterns for inline reply/forward delimiters.
_OUTLOOK_DIVIDER_RE = re.compile(
    r"^\s*-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}\s*$|^\s*_{10,}\s*$",
    re.IGNORECASE,
)
_FORWARD_BEGIN_RE = re.compile(
    r"^\s*Begin forwarded message:\s*$",
    re.IGNORECASE,
)
_ON_WROTE_BODY_RE = re.compile(
    r"^\s*On\s+(?P<rest>.+?)\s+wrote:\s*$",
    re.IGNORECASE,
)
_HEADER_LINE_RE = re.compile(
    r"^(From|Sent|Date|To|Cc|Subject|Message-ID|Reply-To)\s*:\s*(.*)$",
    re.IGNORECASE,
)


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text converter preserving block line breaks."""

    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "blockquote"}

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"p", "div", "li", "tr", "blockquote"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        text = "".join(self._parts)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def _html_to_text(html_str: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html_str)
    parser.close()
    return parser.get_text()


def normalize_utc_datetime(raw_date: str | None) -> datetime | None:
    """Parse an RFC 2822 or common email date string into a timezone-aware UTC datetime."""
    if not raw_date:
        return None
    cleaned = re.sub(r"\s+", " ", raw_date.strip())
    # Remove parenthetical timezone comments like (UTC) or (PST) if needed after standard parse
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass

    # Common Outlook / Gmail inline quote date formats
    cleaned_no_at = re.sub(r"\s+at\s+", " ", cleaned, flags=re.IGNORECASE)
    cleaned_no_tz_label = re.sub(r"\s*\([A-Za-z0-9_/+:-]+\)\s*$", "", cleaned_no_at).strip()
    formats = (
        "%Y-%m-%d %H:%M:%S %z",
        "%Y-%m-%d %H:%M %z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%a, %b %d, %Y %I:%M %p",
        "%a, %b %d, %Y %H:%M",
        "%b %d, %Y %I:%M %p",
        "%b %d, %Y %H:%M",
        "%B %d, %Y %I:%M %p",
        "%B %d, %Y %H:%M",
        "%A, %B %d, %Y %I:%M %p",
        "%A, %B %d, %Y %I:%M:%S %p",
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%d %b %Y %H:%M:%S %z",
        "%d %b %Y %H:%M %z",
        "%d %b %Y %H:%M:%S",
        "%d %b %Y %H:%M",
    )
    for candidate in (cleaned_no_at, cleaned_no_tz_label):
        for fmt in formats:
            try:
                dt = datetime.strptime(candidate, fmt)
                if dt.tzinfo is None:
                    return dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except ValueError:
                continue
    return None


def _parse_address_list(headers: Iterable[str | None]) -> list[str]:
    pairs = getaddresses([h for h in headers if h])
    formatted: list[str] = []
    for name, addr in pairs:
        if name and addr:
            formatted.append(f"{name} <{addr}>")
        elif addr:
            formatted.append(addr)
        elif name:
            formatted.append(name)
    return formatted


def _parse_references(raw_refs: str | None) -> list[str]:
    if not raw_refs:
        return []
    ids = re.findall(r"<[^>]+>", raw_refs)
    if ids:
        return ids
    return [tok.strip() for tok in raw_refs.split() if tok.strip()]


def _safe_filename(name: str | None, fallback: str = "attachment.pdf") -> str:
    if not name:
        return fallback
    base = Path(name.replace("\\", "/")).name.strip()
    return base or fallback


class ExtractedAttachment(BaseModel):
    """PDF attachment bytes and SHA-256 metadata extracted before ClamAV scanning."""

    filename: str
    content_type: str
    raw_bytes: bytes
    sha256: str
    byte_size: int
    origin_rfc_message_id: str | None = None


class ParsedEmailMessage(BaseModel):
    """Single chronological email message in a thread."""

    rfc_message_id: str | None = None
    in_reply_to: str | None = None
    references: list[str] = Field(default_factory=list)
    sender: str = ""
    recipients: list[str] = Field(default_factory=list)
    subject: str = ""
    sent_at_utc: datetime | None = None
    sequence_num: int = 1
    body_text: str = ""


class ParsedEmailThread(BaseModel):
    """Result of parsing an .eml file into chronological messages and PDF attachments."""

    email_filename: str
    thread_key: str = ""
    subject: str = ""
    messages: list[ParsedEmailMessage] = Field(default_factory=list)
    attachments: list[ExtractedAttachment] = Field(default_factory=list)


def _extract_body_and_parts(
    msg: EmailMessage,
    collected_rfc_messages: list[EmailMessage],
    collected_attachments: list[ExtractedAttachment],
    seen_attachment_keys: set[tuple[str, str]],
    origin_rfc_message_id: str | None = None,
) -> str:
    """Extract readable body text for `msg` while gathering nested rfc822 and PDF parts."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if not msg.is_multipart():
        ctype = msg.get_content_type()
        disp = msg.get_content_disposition()
        filename = msg.get_filename()
        if disp == "attachment" or ctype == "application/pdf" or (
            filename and filename.lower().endswith(".pdf")
        ):
            _maybe_collect_pdf(
                msg,
                collected_attachments,
                seen_attachment_keys,
                origin_rfc_message_id=origin_rfc_message_id,
            )
            return ""
        payload = msg.get_content()
        if isinstance(payload, bytes):
            payload = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
        text = str(payload or "")
        return _html_to_text(text) if ctype == "text/html" else text.strip()

    for part in msg.iter_parts():
        ctype = part.get_content_type()
        disp = part.get_content_disposition()
        filename = part.get_filename()

        if ctype == "message/rfc822":
            payload = part.get_payload()
            if isinstance(payload, list):
                for nested in payload:
                    if isinstance(nested, EmailMessage):
                        collected_rfc_messages.append(nested)
            elif isinstance(payload, EmailMessage):
                collected_rfc_messages.append(payload)
            continue

        if disp == "attachment" or ctype == "application/pdf" or (
            filename and filename.lower().endswith(".pdf")
        ):
            _maybe_collect_pdf(
                part,
                collected_attachments,
                seen_attachment_keys,
                origin_rfc_message_id=origin_rfc_message_id,
            )
            continue

        if part.is_multipart():
            nested_text = _extract_body_and_parts(
                part,
                collected_rfc_messages,
                collected_attachments,
                seen_attachment_keys,
                origin_rfc_message_id=origin_rfc_message_id,
            )
            if nested_text:
                plain_parts.append(nested_text)
            continue

        if ctype == "text/plain":
            payload = part.get_content()
            if isinstance(payload, bytes):
                payload = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            if payload:
                plain_parts.append(str(payload).strip())
        elif ctype == "text/html":
            payload = part.get_content()
            if isinstance(payload, bytes):
                payload = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            if payload:
                html_parts.append(_html_to_text(str(payload)))

    if plain_parts:
        return "\n\n".join(p for p in plain_parts if p).strip()
    return "\n\n".join(h for h in html_parts if h).strip()


def _maybe_collect_pdf(
    part: EmailMessage,
    collected_attachments: list[ExtractedAttachment],
    seen_keys: set[tuple[str, str]],
    *,
    origin_rfc_message_id: str | None = None,
) -> None:
    ctype = part.get_content_type()
    filename = _safe_filename(part.get_filename(), fallback="attachment.pdf")
    if ctype != "application/pdf" and not filename.lower().endswith(".pdf"):
        return
    raw_bytes = part.get_payload(decode=True)
    if raw_bytes is None:
        content = part.get_content()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    key = (filename, sha256)
    if key in seen_keys:
        return
    seen_keys.add(key)
    collected_attachments.append(
        ExtractedAttachment(
            filename=filename,
            content_type=ctype,
            raw_bytes=raw_bytes,
            sha256=sha256,
            byte_size=len(raw_bytes),
            origin_rfc_message_id=origin_rfc_message_id,
        )
    )


def _strip_one_quote_level(lines: list[str]) -> str:
    """Strip one leading '>' quote prefix from quoted reply lines."""
    cleaned: list[str] = []
    for line in lines:
        if line.startswith("> "):
            cleaned.append(line[2:])
        elif line.startswith(">"):
            cleaned.append(line[1:])
        else:
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _parse_inline_header_block(
    lines: list[str],
    start_idx: int,
) -> tuple[dict[str, str], int]:
    """Parse consecutive 'Key: Value' lines (e.g. From/Sent/Date/To/Subject)."""
    headers: dict[str, str] = {}
    idx = start_idx
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    while idx < len(lines):
        m = _HEADER_LINE_RE.match(lines[idx].strip())
        if not m:
            break
        headers[m.group(1).lower()] = m.group(2).strip()
        idx += 1
    return headers, idx


def _parse_on_wrote_line(line: str) -> tuple[datetime | None, str] | None:
    """Parse 'On <date>, <sender> wrote:' even when date or sender contains commas."""
    m = _ON_WROTE_BODY_RE.match(line.strip())
    if not m:
        return None
    rest = m.group("rest").strip()
    # Try splitting at each comma from right to left so dates like 'Tue, Nov 11, 2025 at 10:15 AM'
    # parse cleanly without cutting off at the weekday comma.
    comma_positions = [idx for idx, ch in enumerate(rest) if ch == ","]
    for pos in reversed(comma_positions):
        date_candidate = rest[:pos].strip()
        sender_candidate = rest[pos + 1 :].strip()
        if not sender_candidate:
            continue
        parsed_dt = normalize_utc_datetime(date_candidate)
        if parsed_dt is not None:
            return parsed_dt, sender_candidate

    # Fallback: split at last comma if date format wasn't recognized
    if "," in rest:
        date_candidate, sender_candidate = rest.rsplit(",", 1)
        return None, sender_candidate.strip()
    return None


def _split_inline_reply_chain(
    body_text: str,
    *,
    sender: str,
    recipients: list[str],
    subject: str,
    sent_at_utc: datetime | None,
    rfc_message_id: str | None,
    in_reply_to: str | None,
    references: list[str],
) -> list[ParsedEmailMessage]:
    """Recursively split a message body containing inline Outlook/Gmail quote delimiters."""
    if not body_text.strip():
        return [
            ParsedEmailMessage(
                rfc_message_id=rfc_message_id,
                in_reply_to=in_reply_to,
                references=references,
                sender=sender,
                recipients=recipients,
                subject=subject,
                sent_at_utc=sent_at_utc,
                body_text="",
            )
        ]

    lines = body_text.splitlines()
    split_idx: int | None = None
    next_sender = ""
    next_recipients: list[str] = []
    next_subject = subject
    next_sent_at: datetime | None = None
    next_msg_id: str | None = None
    remainder_start_idx: int | None = None

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 1. Outlook / Forwarded divider followed by header block
        if _OUTLOOK_DIVIDER_RE.match(stripped) or _FORWARD_BEGIN_RE.match(stripped):
            headers, after_idx = _parse_inline_header_block(lines, i + 1)
            if headers:
                split_idx = i
                next_sender = headers.get("from", "")
                to_raw = headers.get("to", "")
                cc_raw = headers.get("cc", "")
                next_recipients = _parse_address_list([to_raw, cc_raw])
                next_subject = headers.get("subject", subject)
                next_sent_at = normalize_utc_datetime(headers.get("sent") or headers.get("date"))
                next_msg_id = headers.get("message-id")
                remainder_start_idx = after_idx
                break

        # 2. Standalone Outlook header block (requires at least From + Date/Sent)
        if stripped.lower().startswith("from:"):
            headers, after_idx = _parse_inline_header_block(lines, i)
            if "from" in headers and ("sent" in headers or "date" in headers):
                split_idx = i
                next_sender = headers.get("from", "")
                next_recipients = _parse_address_list([headers.get("to", ""), headers.get("cc", "")])
                next_subject = headers.get("subject", subject)
                next_sent_at = normalize_utc_datetime(headers.get("sent") or headers.get("date"))
                next_msg_id = headers.get("message-id")
                remainder_start_idx = after_idx
                break

        # 3. Gmail / Apple Mail 'On <date>, <sender> wrote:' (single or two-line wrapped)
        on_parsed = _parse_on_wrote_line(stripped)
        if on_parsed is None and stripped.lower().startswith("on ") and i + 1 < len(lines):
            combined = f"{stripped} {lines[i + 1].strip()}"
            on_parsed_two = _parse_on_wrote_line(combined)
            if on_parsed_two is not None:
                on_parsed = on_parsed_two
                remainder_start_idx = i + 2
        if on_parsed is not None:
            parsed_dt, parsed_sender = on_parsed
            split_idx = i
            next_sender = parsed_sender
            next_sent_at = parsed_dt
            if remainder_start_idx is None:
                remainder_start_idx = i + 1
            break

        i += 1

    if split_idx is None or remainder_start_idx is None:
        return [
            ParsedEmailMessage(
                rfc_message_id=rfc_message_id,
                in_reply_to=in_reply_to,
                references=references,
                sender=sender,
                recipients=recipients,
                subject=subject,
                sent_at_utc=sent_at_utc,
                body_text=body_text.strip(),
            )
        ]

    top_body = "\n".join(lines[:split_idx]).strip()
    quoted_body = _strip_one_quote_level(lines[remainder_start_idx:])

    current_msg = ParsedEmailMessage(
        rfc_message_id=rfc_message_id,
        in_reply_to=in_reply_to,
        references=references,
        sender=sender,
        recipients=recipients,
        subject=subject,
        sent_at_utc=sent_at_utc,
        body_text=top_body,
    )
    results = [current_msg]
    if quoted_body:
        results.extend(
            _split_inline_reply_chain(
                quoted_body,
                sender=next_sender,
                recipients=next_recipients,
                subject=next_subject,
                sent_at_utc=next_sent_at,
                rfc_message_id=next_msg_id,
                in_reply_to=None,
                references=[],
            )
        )
    return results


def _sort_messages_chronologically(messages: list[ParsedEmailMessage]) -> list[ParsedEmailMessage]:
    """Order messages earliest-to-latest using UTC timestamps and RFC reply topology."""
    if not messages:
        return []

    # Deduplicate exact copies (e.g., if both inline quote and nested rfc822 appear).
    deduped: list[ParsedEmailMessage] = []
    seen_signatures: set[tuple[str, str, str]] = set()
    for msg in messages:
        dt_key = msg.sent_at_utc.isoformat() if msg.sent_at_utc else ""
        body_key = re.sub(r"\s+", " ", msg.body_text.strip())
        sig = (msg.sender.strip().lower(), dt_key, body_key)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        deduped.append(msg)

    # Compute RFC reference depth as deterministic tie-breaker when timestamps match or are missing.
    id_to_refs: dict[str, set[str]] = {}
    for msg in deduped:
        if msg.rfc_message_id:
            refs = set(msg.references)
            if msg.in_reply_to:
                refs.add(msg.in_reply_to)
            id_to_refs[msg.rfc_message_id] = refs

    def _reply_depth(msg: ParsedEmailMessage) -> int:
        if msg.rfc_message_id and msg.rfc_message_id in id_to_refs:
            return len(id_to_refs[msg.rfc_message_id])
        return len(msg.references) + (1 if msg.in_reply_to else 0)

    epoch_max = datetime.max.replace(tzinfo=timezone.utc)
    indexed = list(enumerate(deduped))
    indexed.sort(
        key=lambda item: (
            item[1].sent_at_utc if item[1].sent_at_utc is not None else epoch_max,
            _reply_depth(item[1]),
            -item[0],  # For inline quotes without timestamps, deeper/later-in-text quotes are older.
        )
    )

    ordered: list[ParsedEmailMessage] = []
    for seq, (_, msg) in enumerate(indexed, start=1):
        ordered.append(msg.model_copy(update={"sequence_num": seq}))
    return ordered


def _compute_thread_key(
    ordered_messages: list[ParsedEmailMessage],
    raw_bytes: bytes,
) -> str:
    """Derive a stable thread_key from RFC root References / In-Reply-To / Message-ID."""
    for msg in ordered_messages:
        if msg.references:
            return f"rfc:{msg.references[0]}"
    for msg in ordered_messages:
        if msg.in_reply_to:
            return f"rfc:{msg.in_reply_to}"
    for msg in ordered_messages:
        if msg.rfc_message_id:
            return f"rfc:{msg.rfc_message_id}"
    return f"eml:{hashlib.sha256(raw_bytes).hexdigest()}"


def parse_eml_bytes(raw_bytes: bytes, email_filename: str = "input.eml") -> ParsedEmailThread:
    """Parse raw .eml bytes into chronologically ordered messages and PDF attachments."""
    root_msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    top_subject = str(root_msg.get("Subject") or "").strip()

    rfc_queue: list[EmailMessage] = [root_msg]
    attachments: list[ExtractedAttachment] = []
    seen_attachment_keys: set[tuple[str, str]] = set()
    all_segments: list[ParsedEmailMessage] = []

    processed_idx = 0
    while processed_idx < len(rfc_queue):
        msg = rfc_queue[processed_idx]
        processed_idx += 1

        rfc_message_id = str(msg.get("Message-ID") or "").strip() or None
        body_text = _extract_body_and_parts(
            msg,
            rfc_queue,
            attachments,
            seen_attachment_keys,
            origin_rfc_message_id=rfc_message_id,
        )
        in_reply_to = str(msg.get("In-Reply-To") or "").strip() or None
        references = _parse_references(msg.get("References"))
        sender_list = _parse_address_list([msg.get("From")])
        sender = sender_list[0] if sender_list else ""
        recipients = _parse_address_list([msg.get("To"), msg.get("Cc")])
        subject = str(msg.get("Subject") or top_subject).strip()
        sent_at_utc = normalize_utc_datetime(msg.get("Date"))

        segments = _split_inline_reply_chain(
            body_text,
            sender=sender,
            recipients=recipients,
            subject=subject,
            sent_at_utc=sent_at_utc,
            rfc_message_id=rfc_message_id,
            in_reply_to=in_reply_to,
            references=references,
        )
        all_segments.extend(segments)

    ordered_messages = _sort_messages_chronologically(all_segments)
    thread_key = _compute_thread_key(ordered_messages, raw_bytes)
    return ParsedEmailThread(
        email_filename=Path(email_filename).name,
        thread_key=thread_key,
        subject=top_subject,
        messages=ordered_messages,
        attachments=attachments,
    )


def parse_eml_file(path: Path | str) -> ParsedEmailThread:
    """Read an .eml file from disk and parse its reply chain and PDF attachments."""
    eml_path = Path(path)
    return parse_eml_bytes(eml_path.read_bytes(), email_filename=eml_path.name)
