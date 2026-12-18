"""Stage 3 deterministic completeness validator (uncovered ink, sparse OCR, table anomalies, confidence)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.extractors.base import PageExtractionResult


class CompletenessReport(BaseModel):
    """Per-page Stage 3 completeness evaluation output."""

    passed: bool
    needs_escalation: bool
    reasons: list[str] = Field(default_factory=list)
    ink_coverage_ratio: float = 0.0
    extracted_bbox_coverage: float = 1.0
    extracted_chars: int = 0
    mean_confidence: float = 0.0
    table_anomalies: list[str] = Field(default_factory=list)
    uncovered_text_strips: list[list[int]] = Field(default_factory=list)
    low_conf_outlier_count: int = 0
    garbled_unit_count: int = 0
    unit_outlier_bboxes: list[list[int]] = Field(default_factory=list)


_PLACEHOLDER_PREFIXES = (
    "[embedded image region",
    "[uncovered graphic",
    "[figure region",
)
_GENERIC_HEADER_RE = re.compile(
    r"^(?:col(?:umn)?[\s_-]*\d+|unnamed(?::\s*\d+)?)$",
    re.IGNORECASE,
)
_DEGENERATE_EMPTY_CELLS = {"", "-", "–", "—"}
_SHORT_NUMERIC_OR_AXIS_RE = re.compile(
    r"^(?:[$£€]?\s*-?\d[\d,]*(?:\.\d+)?%?|"
    r"\d{1,4}[-/]\w{2,4}[-/]\d{2,4}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:total|fy|q[1-4])\s*[:\-\d]*|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b[\w\s,.-]*)$",
    re.IGNORECASE,
)


def _is_placeholder_text(text: str) -> bool:
    low = text.strip().lower()
    return any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _axis_number(cell: Any) -> float | None:
    s = str(cell if cell is not None else "").strip().replace(",", "")
    s = "0" if s in {"O", "o"} else s  # OCR reads a 0 tick as the letter O
    m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?%?", s)
    if not m:
        return None
    v = float(m.group(1))
    return -v if s.startswith("(") else v


def _is_axis_scale(column: list[Any]) -> bool:
    """>= 5 numbers going DOWN by one common step in >= 70% of steps (OCR drops ticks and minus signs).
    Years and row/note numbers go up, so they never match."""
    vals = [v for v in map(_axis_number, column) if v is not None]
    if len(vals) < 5:
        return False
    steps = [round(b - a, 6) for a, b in zip(vals, vals[1:], strict=False)]
    step, count = Counter(steps).most_common(1)[0]
    return step < 0 and count / len(steps) >= 0.7


def detect_table_or_chart_anomalies(
    tables: Iterable[Any],
    units: Iterable[Any],
    profile: Any = None,
) -> list[str]:
    """Detect degenerate flattened/sparse tables or high-vector chart axis fragments (works on models or DB dicts)."""
    anomalies: list[str] = []
    table_list = list(tables or [])
    unit_list = list(units or [])

    for idx, tbl in enumerate(table_list):
        headers = list(_field(tbl, "flattened_headers", None) or [])
        rows = list(_field(tbl, "rows_json", None) or [])
        inferred_cols = len(headers) if headers else max((len(r) for r in rows), default=0)
        col_count = int(_field(tbl, "col_count", None) or inferred_cols)
        row_count = max(int(_field(tbl, "row_count", None) or 0), len(rows))

        # Rule 1: Flattened chart axis/label list (<= 1 column with >= 3 rows)
        if col_count <= 1 and row_count >= 3:
            anomalies.append(f"degenerate_1col_table:table_{idx} ({row_count}x{col_count})")
            continue

        # Rule 2: >= 40% empty/— cells combined with generic auto-generated or blank headers
        total_cells = sum(len(r) for r in rows)
        if total_cells > 0 and headers:
            empty_cells = sum(
                1
                for r in rows
                for cell in r
                if str(cell if cell is not None else "").strip() in _DEGENERATE_EMPTY_CELLS
            )
            empty_ratio = empty_cells / total_cells
            explicit_col_headers = sum(
                1 for h in headers if _GENERIC_HEADER_RE.match(str(h or "").strip())
            )
            blank_or_generic = sum(
                1
                for h in headers
                if not str(h or "").strip() or _GENERIC_HEADER_RE.match(str(h or "").strip())
            )
            has_generic_headers = explicit_col_headers >= 1 or (
                len(headers) >= 2 and (blank_or_generic >= 2 or (blank_or_generic / len(headers)) >= 0.30)
            )
            if empty_ratio >= 0.40 and has_generic_headers:
                anomalies.append(
                    f"sparse_generic_header_table:table_{idx} (empty={empty_ratio:.0%}, generic_headers={blank_or_generic}/{len(headers)})"
                )

        # Rule 2b: Spanning-header column shift or truncated trailing column (>= 3 cols, >= 2 rows)
        if col_count >= 3 and row_count >= 2 and rows:
            empty_cols = [
                c_idx
                for c_idx in range(col_count)
                if all(
                    (c_idx >= len(r) or not str(r[c_idx] if r[c_idx] is not None else "").strip())
                    for r in rows
                )
            ]
            non_note_empty_cols = [
                c_idx
                for c_idx in empty_cols
                if not (
                    c_idx < col_count - 1
                    and c_idx < len(headers)
                    and str(headers[c_idx] or "").strip().lower()
                    in {"note", "notes", "ref", "reference"}
                )
            ]
            has_auto_col_header = any(
                _GENERIC_HEADER_RE.match(str(h or "").strip()) for h in headers
            )
            trailing_col_empty = (col_count - 1) in non_note_empty_cols
            if (
                trailing_col_empty
                or len(non_note_empty_cols) >= 2
                or (bool(non_note_empty_cols) and has_auto_col_header)
            ):
                anomalies.append(
                    f"shifted_or_empty_column:table_{idx} (empty_cols={non_note_empty_cols}/{col_count})"
                )

        # Rule 2c: first column is a chart's y-axis scale read top-down (OCR of a plotted chart taken as a grid)
        if _is_axis_scale(([headers[0]] if headers else []) + [r[0] for r in rows if r]):
            anomalies.append(f"chart_axis_table:table_{idx}")

    # Rule 3: High-vector figure/chart region with unstructured axis/label fragments
    vector_count = int(_field(profile, "vector_drawing_count", 0) or 0)
    page_type = str(_field(profile, "page_type", "") or "").lower()
    has_chart_unit = any(
        str(_field(u, "unit_type", "")).lower() in {"figure", "chart"} for u in unit_list
    )
    high_vector = (
        vector_count >= 100
        or (page_type in {"vector_outlined", "hybrid"} and vector_count >= 50)
        or has_chart_unit
    )
    if high_vector:
        fragment_hits = 0
        for u in unit_list:
            utype = str(_field(u, "unit_type", "")).lower()
            txt = str(_field(u, "content_text", "") or "").strip()
            if not txt:
                continue
            if utype in {"figure", "chart"} or _is_placeholder_text(txt):
                fragment_hits += 1
                continue
            if len(txt) <= 40:
                if _SHORT_NUMERIC_OR_AXIS_RE.match(txt) or (
                    len(txt) <= 24 and (any(ch.isdigit() for ch in txt) or "%" in txt)
                ):
                    fragment_hits += 1
        if fragment_hits >= 4 or (has_chart_unit and fragment_hits >= 2):
            anomalies.append(
                f"high_vector_chart_fragments (vectors={vector_count}, fragments={fragment_hits})"
            )

    return anomalies


def has_degenerate_table_or_chart_anomaly(
    tables: Iterable[Any],
    units: Iterable[Any],
    profile: Any = None,
) -> bool:
    """Return True when extracted tables/units indicate a flattened chart or degenerate sparse table."""
    return bool(detect_table_or_chart_anomalies(tables, units, profile=profile))


_NUMERIC_CELL_RE = re.compile(r"^[\$£€\d.,/%()+–—-]+$")


def _find_uncovered_text_strips(
    ink_mask: np.ndarray,
    covered_mask: np.ndarray,
) -> list[list[int]]:
    """Detect missed horizontal text-line bands outside covered bounding boxes."""
    img_h, img_w = ink_mask.shape[:2]
    if img_h < 40 or img_w < 80:
        return []

    # Exclude pixels immediately adjacent to covered boxes (anti-aliased halos) and outer borders
    covered_expanded = cv2.dilate(
        covered_mask.astype(np.uint8),
        np.ones((5, 9), dtype=np.uint8),
        iterations=1,
    ) > 0
    uncovered = (ink_mask & (~covered_expanded)).astype(np.uint8) * 255

    margin_y = max(4, int(img_h * 0.02))
    margin_x = max(4, int(img_w * 0.02))
    uncovered[:margin_y, :] = 0
    uncovered[-margin_y:, :] = 0
    uncovered[:, :margin_x] = 0
    uncovered[:, -margin_x:] = 0

    if int(uncovered.sum()) == 0:
        return []

    # Subtract thin full-width horizontal/vertical rules and thick solid blocks so only glyph bands remain
    h_rule = cv2.morphologyEx(
        uncovered,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, img_w // 8), 1)),
    )
    v_rule = cv2.morphologyEx(
        uncovered,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, img_h // 10))),
    )
    solid_block = cv2.morphologyEx(
        uncovered,
        cv2.MORPH_OPEN,
        np.ones((max(18, img_h // 120), max(18, img_w // 100)), dtype=np.uint8),
    )
    glyph_only = cv2.subtract(uncovered, cv2.add(cv2.add(h_rule, v_rule), solid_block))

    # Connect characters horizontally into line strips
    horz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, img_w // 90), 3))
    grouped = cv2.dilate(glyph_only, horz_kernel, iterations=1)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_h = max(8, int(img_h * 0.004))
    max_h = max(60, int(img_h * 0.045))
    min_w = max(50, int(img_w * 0.08))

    strips: list[list[int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h < min_h or h > max_h or w < min_w:
            continue
        roi = (glyph_only[y : y + h, x : x + w] > 0)
        density = float(roi.mean())
        if density < 0.025 or density > 0.58:
            continue
        col_active = roi.any(axis=0).astype(np.int8)
        transitions = int(np.sum(np.abs(np.diff(col_active))))
        if transitions < 8:
            continue
        strips.append([int(x), int(y), int(x + w), int(y + h)])

    strips.sort(key=lambda b: (b[1], b[0]))
    return strips[:20]


def _detect_unit_quality_outliers(
    units: Iterable[Any],
    *,
    img_w: int,
    img_h: int,
    conf_threshold: float,
) -> tuple[int, int, list[list[int]]]:
    """Count per-unit low-confidence or garbled-punctuation outliers and collect their image bboxes."""
    low_conf = 0
    garbled = 0
    bboxes: list[list[int]] = []
    for u in units:
        txt = str(_field(u, "content_text", "") or "")
        if _is_placeholder_text(txt):
            continue
        stripped = "".join(txt.split())
        if len(stripped) < 3:
            continue
        conf = float(_field(u, "confidence", 1.0) or 0.0)
        alnum = sum(1 for ch in stripped if ch.isalnum())
        alnum_ratio = alnum / max(1, len(stripped))
        is_num_cell = any(ch.isdigit() for ch in stripped) and bool(_NUMERIC_CELL_RE.match(stripped))
        is_garbled = len(stripped) >= 4 and alnum_ratio < 0.35 and not is_num_cell
        is_low_conf = conf < conf_threshold

        if is_garbled:
            garbled += 1
        if is_low_conf:
            low_conf += 1
        if is_garbled or is_low_conf:
            bb = _field(u, "bbox_json", None)
            if bb is not None and hasattr(bb, "to_image_px"):
                x0, y0, x1, y1 = bb.to_image_px(img_w, img_h)
                bboxes.append([int(x0), int(y0), int(x1), int(y1)])
    return low_conf, garbled, bboxes


def detect_box_diagram(gray: np.ndarray, min_linked_boxes: int = 4) -> bool:
    """True when the page shows a box-and-line diagram: >= min_linked_boxes separate boxes joined by connector lines.

    Works on the rendered image, so text stored as vector outlines or scans behaves the same. Table cells are
    excluded because they touch each other; boxes with no line between them are not a diagram.
    """
    if gray is None or gray.size == 0:
        return False
    scale = 860.0 / gray.shape[1]  # thresholds below are tuned at ~100 DPI
    if abs(scale - 1.0) > 0.05:
        gray = cv2.resize(gray, (860, max(1, round(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    band0, band1 = int(h * 0.06), int(h * 0.94)  # skip running header/footer bands

    ink = (gray < 235).astype(np.uint8)
    ink[:band0] = 0
    ink[band1:] = 0
    # filled boxes merge with the connector lines touching them: also look after opening away thin strokes
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours = list(cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    contours += list(cv2.findContours(opened, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])

    boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < w * 0.04 or bh < h * 0.012 or bw * bh > w * h * 0.12:
            continue
        if cv2.contourArea(c) < 0.85 * bw * bh:  # rectangle-like (clipped corners allowed)
            continue
        boxes.append((x, y, x + bw, y + bh))

    def _area(b: tuple[int, int, int, int]) -> int:
        return (b[2] - b[0]) * (b[3] - b[1])

    def _inside(b: tuple[int, int, int, int], k: tuple[int, int, int, int], pad: int) -> bool:
        return b[0] >= k[0] - pad and b[1] >= k[1] - pad and b[2] <= k[2] + pad and b[3] <= k[3] + pad

    kept: list[tuple[int, int, int, int]] = []
    for b in sorted(boxes, key=_area, reverse=True):  # dedupe inner/outer outlines of one box
        if not any(_inside(b, k, 6) and _area(b) > 0.6 * _area(k) for k in kept):
            kept.append(b)
    kept = [b for b in kept if not any(o is not b and _inside(o, b, 0) for o in kept)]  # drop frames/panels

    def _gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        return max(max(0, max(a[0], b[0]) - min(a[2], b[2])), max(0, max(a[1], b[1]) - min(a[3], b[3])))

    separated = [b for b in kept if all(_gap(b, o) >= 8 for o in kept if o is not b)]
    if len(separated) < min_linked_boxes:
        return False

    lines = (gray < 200).astype(np.uint8)
    lines[:band0] = 0
    lines[band1:] = 0
    for x0, y0, x1, y1 in separated:
        lines[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = 0
    _, labels = cv2.connectedComponents(lines)
    boxes_by_component: dict[int, set[int]] = {}
    r = 10  # arrowheads and connectors may stop just short of a box edge
    for i, (x0, y0, x1, y1) in enumerate(separated):
        oy0, oy1, ox0, ox1 = max(0, y0 - r), min(h, y1 + r), max(0, x0 - r), min(w, x1 + r)
        ring = np.concatenate(
            [
                labels[oy0 : y0 + 4, ox0:ox1].ravel(),
                labels[y1 - 4 : oy1, ox0:ox1].ravel(),
                labels[oy0:oy1, ox0 : x0 + 4].ravel(),
                labels[oy0:oy1, x1 - 4 : ox1].ravel(),
            ]
        )
        for comp in set(ring.tolist()) - {0}:
            boxes_by_component.setdefault(comp, set()).add(i)
    linked: set[int] = set()
    for members in boxes_by_component.values():
        if len(members) >= 2:
            linked |= members
    return len(linked) >= min_linked_boxes


# OCR confusing digits with look-alike letters: "2o25", "3l March", "l0-Year", "c0mpleted", "fina1"
_OCR_MISREAD_RE = re.compile(
    r"(?<![\w.])(?=[0-9oOlI]*[0-9])(?=[0-9oOlI]*[oOlI])[0-9oOlI]{2,}(?!\w)"  # number with o/O/l/I in it
    r"|[a-z][01][a-z]"  # 0 or 1 inside a lowercase word
)


def _misread_matches(text: str) -> list[tuple[re.Match[str], int, str]]:
    """(match, word start, enclosing word) for each digit/letter confusion. Words with '/', '@' or several digits and letters
    (URLs, emails, hashes, codes) are skipped: those mix digits and letters on purpose."""
    out = []
    for m in _OCR_MISREAD_RE.finditer(text):
        start = text.rfind(" ", 0, m.start()) + 1
        end = text.find(" ", m.end())
        word = text[start: end if end >= 0 else len(text)]
        digits, letters = sum(c.isdigit() for c in word), sum(c.isalpha() for c in word)
        if "/" in word or "@" in word or (digits >= 3 and letters >= 3):
            continue
        out.append((m, start, word))
    return out


def _table_texts(tbl: Any) -> list[str]:
    return ([str(_field(tbl, "table_title", "") or "")]
            + [str(h or "") for h in (_field(tbl, "flattened_headers", None) or [])]
            + [str(c or "") for row in (_field(tbl, "rows_json", None) or []) for c in row])


def find_ocr_misreads(units: Iterable[Any], tables: Iterable[Any]) -> list[str]:
    """Digit/letter confusions left in OCR text (units, table titles, headers and cells)."""
    texts = [str(_field(u, "content_text", "") or "") for u in units]
    for tbl in tables:
        texts += _table_texts(tbl)
    return [m.group(0) for t in texts for m, _, _ in _misread_matches(t)]


_TO_DIGIT = str.maketrans("oOlI", "0011")
_TO_LETTER = str.maketrans("01", "ol")


def fix_ocr_misreads(text: str) -> str:
    """Undo the unambiguous confusions: a number with o/O/l/I in it gets digits ('3l March' -> '31 March',
    '2o25' -> '2025'); a lowercase word whose only digits are 0/1 gets letters ('c0mpleted' -> 'completed').
    Anything else is left for a better read."""
    edits: list[tuple[int, int, str]] = []
    for m, w0, word in _misread_matches(text):
        tok = m.group(0)
        if set(tok) <= set("0123456789oOlI"):  # a number
            edits.append((m.start(), m.end(), tok.translate(_TO_DIGIT)))
            continue
        lead = len(word) - len(word.lstrip("([\"'"))
        core = word.strip(".,;:!?()[]'\"")
        if all(c.isalpha() or c in "01" for c in core):  # a word whose only digits are 0/1
            edits.append((w0 + lead, w0 + lead + len(core), core.translate(_TO_LETTER)))
    for a, b, rep in sorted(set(edits), reverse=True):
        text = text[:a] + rep + text[b:]
    return text


_TOTAL_NUM_RE = re.compile(r"^\(?-?[£$€]?\d[\d,]*(?:\.\d+)?\)?$")
_DASH_CELLS = {"-", "–", "—", "nil"}
_TOTAL_LABEL_RE = re.compile(r"^\s*total\b", re.IGNORECASE)
_PART_OF_ROW_ABOVE_RE = re.compile(r"^\s*(of which|including|includes)\b", re.IGNORECASE)
# a total that is not a plain sum of the rows above it
_NOT_A_SUM_RE = re.compile(r"\b(less|net|after|before|excluding|average|movement|change|%)\b|%", re.IGNORECASE)


def _total_cell(cell: Any) -> tuple[float, int] | None:
    """(value, decimals) of a table amount; a dash is 0. None when the cell is not a plain amount."""
    text = str(cell or "").strip().replace(" ", "").replace("−", "-")
    if text.lower() in _DASH_CELLS:
        return 0.0, 0
    if not _TOTAL_NUM_RE.match(text):
        return None
    negative = text.startswith("(") and text.endswith(")") or text.startswith("-")
    digits = text.strip("()").lstrip("-").lstrip("£$€").replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    value = float(digits)
    return (-value if negative else value), decimals


def find_total_mismatches(tables: Iterable[Any]) -> list[str]:
    """Table 'Total' rows that no reading of the rows above them adds up to: '<title>:<row>:<column>'.

    Readings per column: the rows since the previous total, the previous totals (a grand total of subtotals), both,
    or the last total plus the rows after it. A small rounding difference (one unit of the last decimal place per
    addend) is allowed. A total with no heading or total above it may continue a table from the previous page, so
    there a column is flagged only when another column of the same row adds up (the rows above are complete).
    Note: a document whose own figures do not add up is flagged too.
    """
    out: list[str] = []
    for tbl in tables:
        rows = [list(r) for r in (_field(tbl, "rows_json", []) or [])]
        headers = list(_field(tbl, "flattened_headers", []) or [])
        title = _field(tbl, "table_title", "") or ""
        block: list[list[Any]] = []
        since_total: list[list[Any]] = []  # like block, but sub-headings do not split it
        since_heading: list[list[Any]] | None = None  # rows after the first sub-heading since the last total
        totals: list[list[Any]] = []
        block_from_table_start = True
        for row in rows:
            label = str(row[0] if row else "").strip()
            if not _TOTAL_LABEL_RE.match(label):
                if label and not any(str(c or "").strip() for c in row[1:]):
                    block, block_from_table_start = [], False  # a heading row ('Spend:') starts a new section
                    if since_heading is None:
                        since_heading = []
                    continue
                if not _PART_OF_ROW_ABOVE_RE.match(label) and any(_total_cell(c) is not None and str(c).strip() for c in row[1:]):
                    block.append(row)
                    since_total.append(row)
                    if since_heading is not None:
                        since_heading.append(row)
                continue
            if not _NOT_A_SUM_RE.search(label):
                bad_cols, good_cols = [], 0
                for j in range(1, len(row)):
                    total = _total_cell(row[j])
                    if total is None or not str(row[j]).strip():
                        continue
                    # one row above can be a total's only part
                    groups = [(block, 1), (since_total, 2), (since_heading or [], 2), (totals, 2), (block + totals, 2),
                              (totals[-1:] + block, 2)]
                    candidates = []
                    for group, min_rows in groups:
                        cells = [_total_cell(r[j]) if j < len(r) else None for r in group]
                        if len(group) >= min_rows and all(c is not None for c in cells):
                            dec = max([total[1], *(c[1] for c in cells)])
                            candidates.append((sum(c[0] for c in cells), len(cells) * 10 ** -dec))
                    if not candidates:
                        continue
                    if all(abs(sv - total[0]) > tol + 1e-9 for sv, tol in candidates):
                        bad_cols.append(headers[j] if j < len(headers) else f"col_{j + 1}")
                    elif total[0] != 0:  # a column of dashes adding up shows nothing about missing rows
                        good_cols += 1
                if bad_cols and (not (block_from_table_start and not totals) or good_cols):
                    out.extend(f"{title}:{label}:{col}" for col in bad_cols)
            totals.append(row)
            block, since_total, since_heading, block_from_table_start = [], [], None, False
    return out


def evaluate_page_completeness(
    result: PageExtractionResult,
    png_bytes: bytes,
    settings: Settings | None = None,
    profile: Any = None,
) -> CompletenessReport:
    """Validate extraction completeness against the 300-DPI PNG ink mask and table invariants."""
    cfg = settings or get_settings()

    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return CompletenessReport(
            passed=False,
            needs_escalation=True,
            reasons=["invalid_page_render"],
            ink_coverage_ratio=0.0,
            extracted_bbox_coverage=0.0,
            extracted_chars=0,
            mean_confidence=result.mean_confidence,
        )

    img_h, img_w = gray.shape[:2]
    ink_mask = gray < 225
    # Ignore 4px outer scan margin if image is large enough
    if img_h > 20 and img_w > 20:
        ink_mask[:4, :] = False
        ink_mask[-4:, :] = False
        ink_mask[:, :4] = False
        ink_mask[:, -4:] = False

    ink_coverage_ratio = float(ink_mask.mean())
    total_ink_pixels = int(ink_mask.sum())

    covered_mask = np.zeros_like(ink_mask, dtype=bool)
    extracted_chars = 0

    for unit in result.units:
        is_placeholder = _is_placeholder_text(unit.content_text)
        if not is_placeholder:
            extracted_chars += len("".join(unit.content_text.split()))
        if unit.bbox_json is None:
            continue
        # Placeholders indicate unextracted image/chart areas; do not count them as covered ink.
        if is_placeholder and result.extractor != "vision_llm":
            continue
        x0, y0, x1, y1 = unit.bbox_json.to_image_px(img_w, img_h)
        pad = 4
        covered_mask[max(0, y0 - pad) : min(img_h, y1 + pad), max(0, x0 - pad) : min(img_w, x1 + pad)] = True

    table_anomalies: list[str] = []
    # Pre-count total extracted chars across units + tables so order of multiple tables never matters.
    total_table_chars = sum(
        sum(len("".join(h.split())) for h in tbl.flattened_headers)
        + sum(len("".join(c.split())) for row in tbl.rows_json for c in row)
        for tbl in result.tables
    )
    high_conf_with_text = (
        result.mean_confidence >= 0.90
        and (extracted_chars + total_table_chars) >= cfg.sparse_text_min_chars
    )

    for idx, tbl in enumerate(result.tables):
        header_chars = sum(len("".join(h.split())) for h in tbl.flattened_headers)
        row_chars = sum(len("".join(c.split())) for row in tbl.rows_json for c in row)
        extracted_chars += header_chars + row_chars

        if tbl.bbox_json is not None:
            x0, y0, x1, y1 = tbl.bbox_json.to_image_px(img_w, img_h)
            pad = 6
            covered_mask[
                max(0, y0 - pad) : min(img_h, y1 + pad),
                max(0, x0 - pad) : min(img_w, x1 + pad),
            ] = True

        # (c) Table column-count / empty-cell anomaly checks
        if tbl.col_count <= 0 or tbl.row_count <= 0:
            tbl.integrity_status = "empty_table"
            table_anomalies.append(f"table_{idx}:empty_table")
            continue

        bad_col_rows = [r for r in tbl.rows_json if len(r) != tbl.col_count]
        if bad_col_rows:
            tbl.integrity_status = "anomalous_columns"
            table_anomalies.append(f"table_{idx}:anomalous_columns")
            continue

        total_cells = tbl.row_count * tbl.col_count
        empty_cells = sum(1 for row in tbl.rows_json for cell in row if not cell.strip())
        if total_cells >= 4 and (empty_cells / total_cells) > cfg.table_empty_cell_max_ratio:
            # High-confidence financial statements often contain sparse subtotal/spacer rows.
            # Reserve escalation for completely blank tables or lower-confidence extractions.
            if empty_cells == total_cells or not high_conf_with_text:
                tbl.integrity_status = "high_empty_cells"
                table_anomalies.append(f"table_{idx}:high_empty_cells")
        elif tbl.integrity_status != "valid":
            table_anomalies.append(f"table_{idx}:{tbl.integrity_status}")

    covered_ink_pixels = int((ink_mask & covered_mask).sum())
    extracted_bbox_coverage = (
        round(covered_ink_pixels / total_ink_pixels, 4) if total_ink_pixels > 0 else 1.0
    )

    reasons: list[str] = []
    # (a) Uncovered non-white ink vs extracted bboxes
    if (
        ink_coverage_ratio > cfg.sparse_text_min_ink_ratio
        and extracted_bbox_coverage < cfg.incomplete_bbox_coverage_threshold
    ):
        reasons.append("incomplete_bbox_coverage")

    # (b) < 10 chars with > 1.5% ink
    if (
        extracted_chars < cfg.sparse_text_min_chars
        and ink_coverage_ratio > cfg.sparse_text_min_ink_ratio
    ):
        reasons.append("sparse_text_high_ink")

    # (c) Table integrity anomalies + chart/degenerate-table escalation gate
    if result.extractor != "vision_llm":
        if result.raw_metadata.get("unparsed_multicolumn_table"):
            table_anomalies.append("unparsed_multicolumn_borderless_table")
        if result.raw_metadata.get("table_text_loss"):  # OCR text inside a table box that no cell kept
            table_anomalies.append(f"table_text_loss:{result.raw_metadata['table_text_loss']}")
        degenerate_anomalies = detect_table_or_chart_anomalies(
            result.tables, result.units, profile=profile
        )
        for anom in degenerate_anomalies:
            if anom not in table_anomalies:
                table_anomalies.append(anom)

    # (c1) a Total row that the rows above it do not add up to: a misread cell, a dropped row or a shifted column
    total_mismatches = find_total_mismatches(result.tables)
    if total_mismatches:
        table_anomalies.extend(f"total_mismatch:{m}" for m in total_mismatches)
        reasons.append(f"table_total_mismatch:{len(total_mismatches)}")

    if table_anomalies:
        reasons.append("table_anomaly")

    # (c2) OCR digit/letter misreads: values and dates must be exact, so the page needs a better read
    if result.extractor != "vision_llm" and not result.extractor.startswith("pymupdf"):
        misreads = find_ocr_misreads(result.units, result.tables)
        if misreads:
            reasons.append(f"ocr_misreads:{len(misreads)}")

    # (d) Low confidence or un-interpreted figure/chart regions
    if (
        result.mean_confidence < cfg.confidence_escalation_threshold
        and ink_coverage_ratio > 0.002
    ):
        reasons.append("low_confidence")

    has_uninterpreted_visual = (
        result.extractor != "vision_llm"
        and (
            result.has_figure_or_chart
            or any(u.unit_type in {"figure", "chart"} for u in result.units)
        )
    )
    if has_uninterpreted_visual:
        reasons.append("figure_or_chart_region")

    # box-and-line diagrams lose their hierarchy in OCR text: send them to the vision model
    if result.extractor != "vision_llm" and detect_box_diagram(gray):
        reasons.append("box_diagram")

    uncovered_text_strips: list[list[int]] = []
    low_conf_outliers = 0
    garbled_units = 0
    outlier_bboxes: list[list[int]] = []
    if result.extractor != "vision_llm":
        uncovered_text_strips = _find_uncovered_text_strips(ink_mask, covered_mask)
        if uncovered_text_strips:
            reasons.append("uncovered_text_strip")

        low_conf_outliers, garbled_units, outlier_bboxes = _detect_unit_quality_outliers(
            result.units,
            img_w=img_w,
            img_h=img_h,
            conf_threshold=cfg.unit_outlier_confidence_threshold,
        )
        if garbled_units >= 1 or low_conf_outliers >= 1:
            reasons.append("unit_low_conf_or_garble")

    needs_escalation = len(reasons) > 0
    return CompletenessReport(
        passed=not needs_escalation,
        needs_escalation=needs_escalation,
        reasons=reasons,
        ink_coverage_ratio=round(ink_coverage_ratio, 6),
        extracted_bbox_coverage=extracted_bbox_coverage,
        extracted_chars=extracted_chars,
        mean_confidence=result.mean_confidence,
        table_anomalies=table_anomalies,
        uncovered_text_strips=uncovered_text_strips,
        low_conf_outlier_count=low_conf_outliers,
        garbled_unit_count=garbled_units,
        unit_outlier_bboxes=outlier_bboxes,
    )
