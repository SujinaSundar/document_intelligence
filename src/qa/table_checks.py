"""Arithmetic cross-checks over the tables placed in a QA prompt.

Models rarely notice on their own that a printed total does not add up, that a balance does not roll forward, or that
one item carries different amounts in two tables. These checks compute that from the tables' own cells and hand the
results to the model as facts to explain (Financial.pdf Q10: an Annex table's sign error and three different
"benefits paid" figures went unreported by both Gemini and the local model).
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

MAX_CHECKS = 12
_DASHES = {"-", "–", "—"}
_NUM = re.compile(r"^\(?-?\d+(?:\.\d+)?\)?$")
_PERIOD = re.compile(r"\b(?:20\d{2}-\d{2}|\d{1,2} [A-Z][a-z]+ 20\d{2}|20\d{2})\b")
_PLACEHOLDER = re.compile(r"^col_\d+$")
_OPENING = re.compile(r"^(?:balance at (?:1 |the start|beginning)|at (?:the )?(?:start|beginning) of|opening|"
                      r"brought forward|at 1 [a-z]+)", re.I)
_CLOSING = re.compile(r"^(?:balance at (?:3[01] |the end)|at (?:the )?end of|closing|carried forward|at 3[01] [a-z]+)",
                      re.I)
_TOTAL_ROW = re.compile(r"^total\b", re.I)

Cell = tuple[Decimal, int] | None  # (value, decimal places); None = blank cell


def _cell(text: str) -> Cell:
    s = text.strip().replace(",", "").replace("£", "").replace("$", "").replace("€", "")
    if s in _DASHES:
        return Decimal(0), 0
    if not s or not _NUM.match(s):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = Decimal(s)
    except InvalidOperation:
        return None
    return (-v if neg else v), (len(s.split(".", 1)[1]) if "." in s else 0)


def _parse(md: str) -> tuple[list[str], list[list[str]]]:
    lines = [ln.strip() for ln in md.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return [], []
    split = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
    headers = split[0]
    rows = [r for r in split[1:] if not all(re.fullmatch(r":?-{3,}:?", c) for c in r if c)]
    return headers, [(r + [""] * len(headers))[: len(headers)] for r in rows]


def _fmt(v: Decimal, d: int) -> str:
    return f"{v:,.{d}f}"


def _agrees(target: Decimal, total: Decimal, decimals: int, n_terms: int) -> bool:
    # each printed figure is rounded by up to half a unit of its last digit
    return abs(target - total) <= Decimal(10) ** -decimals * Decimal(n_terms + 1) / 2


def _is_data_row(label: str, cells: list[Cell]) -> bool:
    return not label.rstrip().endswith(":") and any(c is not None and c[0] != 0 for c in cells)


def _period(header: str) -> str | None:
    m = _PERIOD.search(header)
    return m.group(0) if m else None


def _norm_label(label: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", label.lower().lstrip("-–— "))
    return re.sub(r"\s+", " ", s).strip()


def _table_checks(alias: str, headers: list[str], rows: list[list[str]]) -> tuple[list[str], int]:
    found: list[str] = []
    passed = 0
    value_cols = [j for j in range(1, len(headers)) if headers[j].strip().lower() != "note"]
    parsed = [(r[0], [_cell(r[j]) if j < len(r) else None for j in range(len(headers))]) for r in rows]

    # 1. a Total column equals the sum of the other columns of its period
    for t in value_cols:
        if not re.search(r"\btotal\b", headers[t], re.I):
            continue
        p = _period(headers[t])
        parts = [j for j in value_cols if j != t and _period(headers[j]) == p
                 and not re.search(r"\btotal\b", headers[j], re.I)]
        if len(parts) < 2:
            continue
        for label, cells in parsed:
            vals = [cells[j] for j in parts]
            if cells[t] is None or any(v is None for v in vals) or not _is_data_row(label, cells):
                continue
            s = sum((v[0] for v in vals), Decimal(0))
            d = max([cells[t][1], *(v[1] for v in vals)])
            if _agrees(cells[t][0], s, d, len(vals)):
                passed += 1
                continue
            terms = " + ".join(f"{headers[j]} {_fmt(v[0], d)}" for j, v in zip(parts, vals, strict=True))
            found.append(f"{alias} '{label}': {terms} = {_fmt(s, d)}, but '{headers[t]}' shows "
                         f"{_fmt(cells[t][0], d)} (difference {_fmt(cells[t][0] - s, d)}).")

    # 2. a 'Total ...' row equals the rows above it (back to a heading or the previous total)
    # 3. an opening balance plus the movements below it equals the closing balance
    block: list[tuple[str, list[Cell]]] = []
    opening: tuple[str, list[Cell]] | None = None
    moves: list[tuple[str, list[Cell]]] = []
    for label, cells in parsed:
        if opening is not None and _CLOSING.match(label):
            for j in value_cols:
                ops = [opening[1][j], *(m[1][j] for m in moves)]
                if cells[j] is None or any(o is None for o in ops):
                    continue
                s = sum((o[0] for o in ops), Decimal(0))
                d = max([cells[j][1], *(o[1] for o in ops)])
                if _agrees(cells[j][0], s, d, len(ops)):
                    passed += 1
                    continue
                found.append(f"{alias} '{headers[j]}': '{opening[0]}' {_fmt(opening[1][j][0], d)} plus the "
                             f"{len(moves)} movements below it = {_fmt(s, d)}, but '{label}' shows "
                             f"{_fmt(cells[j][0], d)} (difference {_fmt(cells[j][0] - s, d)}).")
            opening, moves, block = None, [], []
            continue
        if _OPENING.match(label):
            opening, moves, block = (label, cells), [], []
            continue
        if opening is not None:
            if _is_data_row(label, cells):
                moves.append((label, cells))
            continue
        if _TOTAL_ROW.match(label):
            if len(block) >= 2:
                for j in value_cols:
                    ops = [b[1][j] for b in block]
                    if cells[j] is None or any(o is None for o in ops):
                        continue
                    s = sum((o[0] for o in ops), Decimal(0))
                    d = max([cells[j][1], *(o[1] for o in ops)])
                    if _agrees(cells[j][0], s, d, len(ops)):
                        passed += 1
                        continue
                    found.append(f"{alias} '{headers[j]}': the {len(block)} rows above '{label}' sum to "
                                 f"{_fmt(s, d)}, but it shows {_fmt(cells[j][0], d)} "
                                 f"(difference {_fmt(cells[j][0] - s, d)}).")
            block = []
            continue
        if _is_data_row(label, cells):
            block.append((label, cells))
        elif not any(c is not None for c in cells[1:]):
            block = []  # a heading row starts a new block
    return found, passed


def _item_values(headers: list[str], rows: list[list[str]]) -> dict[tuple[str, str], tuple[set[Decimal], list[str], int]]:
    """Per (item label, period): the table's figure for it, taken from the period's Total column or its only column."""
    out: dict[tuple[str, str], tuple[set[Decimal], list[str], int]] = {}
    by_period: dict[str, list[int]] = {}
    for j in range(1, len(headers)):
        p = _period(headers[j])
        if p and headers[j].strip().lower() != "note":
            by_period.setdefault(p, []).append(j)
    for p, cols in by_period.items():
        totals = [j for j in cols if re.search(r"\btotal\b", headers[j], re.I)]
        col = totals[0] if len(totals) == 1 else (cols[0] if len(cols) == 1 else None)
        if col is None:
            continue
        for r in rows:
            label = _norm_label(r[0])
            c = _cell(r[col])
            if (len(label.split()) < 3 or c is None or c[0] == 0
                    or _OPENING.match(label) or _CLOSING.match(label) or _TOTAL_ROW.match(label)):
                continue
            vals, raws, d = out.get((label, p), (set(), [], 0))
            vals.add(abs(c[0]))
            out[(label, p)] = (vals, [*raws, r[col].strip()], max(d, c[1]))
    return out


def table_checks(tables: list[dict[str, Any]]) -> list[str]:
    """Discrepancies found in the prompt's tables (each dict has 'alias' and 'markdown_text'), plus one line saying
    how many checks agreed. Tables whose columns the extractor could not name ('col_8') are skipped: their cells may
    sit under the wrong header."""
    found: list[str] = []
    passed = 0
    items: dict[tuple[str, str], list[tuple[str, set[Decimal], list[str], int]]] = {}
    for t in tables:
        headers, rows = _parse(str(t.get("markdown_text") or ""))
        if len(headers) < 2 or any(_PLACEHOLDER.match(h) for h in headers):
            continue
        alias = str(t.get("alias") or "")
        f, n = _table_checks(alias, headers, rows)
        found += f
        passed += n
        for key, (vals, raws, d) in _item_values(headers, rows).items():
            items.setdefault(key, []).append((alias, vals, raws, d))

    # 4. one item with different amounts in different tables (signs differ by convention, so compare sizes)
    for (label, period), seen in items.items():
        if len(seen) < 2:
            continue
        d = max(s[3] for s in seen)
        sizes = [v for s in seen for v in s[1]]
        if max(sizes) - min(sizes) <= Decimal(10) ** -d / 2 * 2:
            passed += 1
            continue
        where = "; ".join(f"{' / '.join(dict.fromkeys(raws))} {alias}" for alias, _, raws, _ in seen)
        # two tables printing the same amount for another item of that period cover the same scope
        same = next(((a1, a2, other) for (other, p2), seen2 in items.items() if p2 == period and other != label
                     for i, (a1, v1, _, _) in enumerate(seen2) for (a2, v2, _, _) in seen2[i + 1:]
                     if a1 != a2 and {a1, a2} <= {s[0] for s in seen} and v1 == v2), None)
        scope = (f"{same[0]} and {same[1]} agree on '{same[2]}' ({period}), so they cover the same scope and scope "
                 "does not explain the difference" if same else "the tables may cover different scope")
        found.append(f"'{label}' ({period}) differs between tables: {where} ({scope}).")

    if not found and not passed:
        return []
    return [*found[:MAX_CHECKS], f"{passed} other totals, balances and repeated figures checked agree."]
