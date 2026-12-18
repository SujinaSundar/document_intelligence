"""Cross-references between sections of one PDF: "Note 10", "see Note 27", "Annex C", and the Note column of a
primary statement ("Net pension asset | 10"). Each reference is linked to the page range of the section it names,
found from the numbered note / lettered annex headings already stored on chunks. Built from stored chunks and
tables only (no re-extraction, no re-embedding), so it can be rebuilt at any time."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

# a section runs from its heading to the page before the next one, but never further than this (headings OCR missed
# would otherwise stretch one note over the next ones)
MAX_SECTION_PAGES = 4

_NOTE_HEADING = re.compile(r"^\s*(\d{1,2})\.\s+[A-Z]")
_SUBNOTE_HEADING = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+[A-Z]")
_ANNEX_HEADING = re.compile(r"\bAnnex\s+([A-Z])\b")
_NOTE_REF = re.compile(
    r"\bNotes?\s+(\d{1,2}(?:\.\d+)?(?:\s*(?:,|&|and|to|-|–)\s*\d{1,2}(?:\.\d+)?)*)", re.IGNORECASE
)
_ANNEX_REF = re.compile(r"\bAnnex(?:es)?\s+([A-Z])\b")
_NOTE_CELL = re.compile(r"^\s*(\d{1,2})(?:\.\d+)?\s*$")


@dataclass(frozen=True)
class SectionRange:
    kind: str  # "note" | "annex"
    label: str  # "10" | "C"
    start_page: int
    end_page: int


def _order_key(kind: str, label: str) -> int:
    return int(label) if kind == "note" else ord(label)


def subnote_pages(headings: list[tuple[int, str]]) -> dict[str, list[int]]:
    """Pages of sub-note headings ('1.3 Basis of consolidation'), keyed '1.3'."""
    out: dict[str, list[int]] = {}
    for page, heading_path in headings:
        for part in str(heading_path or "").split(">"):
            if m := _SUBNOTE_HEADING.match(part):
                out.setdefault(m.group(1), []).append(page)
    return out


def section_runs(headings: list[tuple[int, str]]) -> dict[str, list[list[tuple[int, str]]]]:
    """Group numbered-note and lettered-annex headings into runs (a run restarts when the number goes back down:
    a ministers' list "1.-7.", the notes "1.-29.", a second set of accounts "1.-6.")."""
    found: dict[str, dict[tuple[int, str], None]] = {"note": {}, "annex": {}}
    for page, heading_path in headings:
        for part in str(heading_path or "").split(">"):
            if m := _NOTE_HEADING.match(part):
                found["note"][(page, m.group(1))] = None
            if m := _ANNEX_HEADING.search(part):
                found["annex"][(page, m.group(1))] = None
    runs: dict[str, list[list[tuple[int, str]]]] = {"note": [], "annex": []}
    for kind, entries in found.items():
        current: list[tuple[int, str]] = []
        for page, label in sorted(entries, key=lambda e: (e[0], _order_key(kind, e[1]))):
            if current and _order_key(kind, label) < _order_key(kind, current[-1][1]):
                runs[kind].append(current)
                current = []
            if not current or _order_key(kind, label) > _order_key(kind, current[-1][1]):
                current.append((page, label))  # a repeated heading keeps its first page
        if current:
            runs[kind].append(current)
    return runs


def resolve_section(
    runs: dict[str, list[list[tuple[int, str]]]],
    kind: str,
    label: str,
    from_page: int,
    last_page: int,
    *,
    sub_pages: list[int] | None = None,
) -> SectionRange | None:
    """The section a reference on from_page names: in the run nearest that page (the notes after a statement, the
    notes around a note), never another run's same number. A sub-note reference ('Note 1.3') only matches a run that
    has that sub-note heading (sub_pages), so a numbered list elsewhere cannot capture it."""
    best: tuple[int, int, SectionRange] | None = None
    for run in runs.get(kind, []):
        idx = next((i for i, (_, lab) in enumerate(run) if lab == label), None)
        if idx is None:
            continue
        first, last = run[0][0], run[-1][0]
        if sub_pages is not None and not any(first <= p <= last + MAX_SECTION_PAGES for p in sub_pages):
            continue
        dist = 0 if first <= from_page <= last else min(abs(from_page - first), abs(from_page - last))
        start = run[idx][0]
        nxt = run[idx + 1][0] if idx + 1 < len(run) else last_page + 1
        end = max(start, min(nxt - 1 if nxt > start else start, start + MAX_SECTION_PAGES - 1, last_page))
        cand = SectionRange(kind, label, start, end)
        key = (dist, 0 if first >= from_page else 1)  # tie: prefer the run that follows the reference
        if best is None or key < best[:2]:
            best = (*key, cand)
    return best[2] if best else None


def note_labels(text: str) -> list[tuple[str, str | None]]:
    """(note number, sub-note or None) referenced in free text: 'Note 10', 'see Note 27', 'Notes 7, 9, and 11-15',
    'Note 1.3' -> ('1', '1.3')."""
    out: list[tuple[str, str | None]] = []
    for m in _NOTE_REF.finditer(text):
        for n in re.findall(r"\d{1,2}(?:\.\d+)?", m.group(1)):
            out.append((n.split(".")[0], n if "." in n else None))
        for a, b in re.findall(r"(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})", m.group(1)):
            if 0 < int(b) - int(a) <= 10:
                out += [(str(k), None) for k in range(int(a), int(b) + 1)]
    return list(dict.fromkeys(out))


def annex_labels(text: str) -> list[str]:
    return list(dict.fromkeys(_ANNEX_REF.findall(text)))


def note_column_refs(headers: list[str], rows: list[list[str]]) -> list[tuple[str, str]]:
    """(row label, note number) for a statement table with a 'Note' column."""
    col = next((i for i, h in enumerate(headers) if str(h).strip().lower() in {"note", "notes"}), None)
    if col is None:
        return []
    out = []
    for row in rows:
        if col < len(row) and (m := _NOTE_CELL.match(str(row[col]))) and row and str(row[0]).strip():
            out.append((str(row[0]).strip(), m.group(1)))
    return out


def build_source_references(conn: psycopg.Connection, source_id: UUID) -> int:
    """Rebuild every section reference of one source from its stored chunks and current tables."""
    sid = str(source_id)
    chunks = conn.execute(
        "SELECT chunk_id, physical_page_num, chunk_type, parent_table_id, content_text, metadata_json "
        "FROM chunks WHERE source_id = %s AND physical_page_num IS NOT NULL",
        (sid,),
    ).fetchall()
    tables = conn.execute(
        """
        SELECT st.table_id, st.physical_page_num, st.flattened_headers, st.rows_json
        FROM structured_tables st
        LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
        WHERE st.source_id = %s AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
        """,
        (sid,),
    ).fetchall()
    conn.execute("DELETE FROM section_references WHERE source_id = %s", (sid,))
    if not chunks:
        return 0

    def _meta(r: dict[str, Any]) -> dict[str, Any]:
        m = r.get("metadata_json") or {}
        return json.loads(m) if isinstance(m, str) else m

    headings = [(int(r["physical_page_num"]), str(_meta(r).get("heading_path") or "")) for r in chunks]
    runs = section_runs(headings)
    subs = subnote_pages(headings)
    last_page = max(p for p, _ in headings)

    rows: list[tuple[Any, ...]] = []

    def _add(
        kind: str, label: str, page: int, chunk_id: Any, table_id: Any, row_label: str | None, sub: str | None = None
    ) -> None:
        sec = resolve_section(runs, kind, label, page, last_page, sub_pages=subs.get(sub, []) if sub else None)
        if sec is not None:
            rows.append((sid, page, chunk_id, table_id, kind, label, row_label, sec.start_page, sec.end_page))

    for r in chunks:
        if r["chunk_type"] == "table_row_group":
            continue  # a table's Note column is read from the table itself, with its row labels
        # the chunker's '[Section: Annex C: ...]' header names the chunk's own section; it is not a reference
        text = "\n".join(ln for ln in str(r["content_text"] or "").splitlines()
                         if not ln.startswith(("[Section:", "[Table:", "[Figure", "[Unit:")))
        page = int(r["physical_page_num"])
        for lab, sub in note_labels(text):
            _add("note", lab, page, str(r["chunk_id"]), None, None, sub)
        for lab in annex_labels(text):
            _add("annex", lab, page, str(r["chunk_id"]), None, None)
    for t in tables:
        headers = t["flattened_headers"]
        data = t["rows_json"]
        headers = json.loads(headers) if isinstance(headers, str) else headers or []
        data = json.loads(data) if isinstance(data, str) else data or []
        for row_label, lab in note_column_refs([str(h) for h in headers], [[str(c) for c in row] for row in data]):
            _add("note", lab, int(t["physical_page_num"]), None, str(t["table_id"]), row_label)

    if rows:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO section_references (source_id, from_page, from_chunk_id, from_table_id, kind, label, "
                "row_label, target_start_page, target_end_page) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
    return len(rows)
