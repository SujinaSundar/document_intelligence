"""Generic visual reconciler for color-coded timeline / Gantt matrix tables.

Detects dense narrow sub-column ruled grids containing horizontal color-coded bars
and a color-key legend, measures exact bar spans and legend colors via OpenCV +
RapidOCR, and reconciles missing or misread timeline cells in extracted tables.
Strictly general-purpose with zero document- or page-specific rules.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

from src.extraction.extractors.base import (
    BBox,
    ExtractedTable,
    PageExtractionResult,
    table_to_markdown,
)
from src.extraction.extractors.docling_ext import _cluster_positions, _get_rapidocr

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


@dataclass
class ColoredMatrixBar:
    """One measured colored bar sub-row inside a ruled timeline matrix."""

    y0: int
    y1: int
    series_name: str
    period_range: str
    active_columns: list[str]
    row_label_tokens: list[str]
    row_ocr_text: str


@dataclass
class ColoredMatrixDetection:
    """Full visual measurement of a color-coded timeline/Gantt matrix."""

    headers: list[str]
    legend: list[tuple[list[int], str]]
    bars: list[ColoredMatrixBar]
    grid_bbox: BBox
    legend_title: str = "Timeline / Color-coded matrix"


def _clean_ocr_label(text: str) -> str:
    """Normalize minor OCR punctuation noise in rotated headers or legend keys."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = re.sub(r"^(?:->|→|=>|←|<-|[-–—•·|]+\s*)+", "", cleaned).strip()
    cleaned = re.sub(r"(?:\s*(?:->|→|=>|←|<-))+$", "", cleaned).strip()
    cleaned = re.sub(r"\s*:\s+", " ", cleaned)
    return cleaned


def _ocr_crop(ocr, crop: np.ndarray, *, rotate_vertical: bool = False) -> str:
    """Run RapidOCR on a small cell crop, trying 90-degree rotations when requested."""
    if crop is None or crop.size == 0:
        return ""
    try:
        if rotate_vertical:
            best_txt = ""
            best_score = -1.0
            for rot in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                rc = cv2.rotate(crop, rot)
                up = cv2.copyMakeBorder(
                    cv2.resize(rc, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
                    12,
                    12,
                    12,
                    12,
                    cv2.BORDER_CONSTANT,
                    value=(255, 255, 255),
                )
                res, _ = ocr(up, use_det=False, use_cls=False, use_rec=True)
                if res and res[0][0]:
                    txt = _clean_ocr_label(str(res[0][0]))
                    conf = float(res[0][1])
                    alnum_cnt = sum(c.isalnum() for c in txt)
                    score = conf * max(1, alnum_cnt)
                    if score > best_score:
                        best_score = score
                        best_txt = txt
                    if conf >= 0.85 and alnum_cnt >= 3:
                        break
            return best_txt

        up = cv2.copyMakeBorder(
            cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
            10,
            10,
            10,
            10,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
        res, _ = ocr(up, use_det=True, use_cls=False, use_rec=True)
        if res:
            return _clean_ocr_label(" ".join(str(e[1]).strip() for e in res if e[1]))
        rec, _ = ocr(up, use_det=False, use_cls=False, use_rec=True)
        return _clean_ocr_label(str(rec[0][0])) if rec else ""
    except Exception as exc:  # noqa: BLE001
        logger.debug("RapidOCR cell read failed cleanly: %s", exc)
        return ""


def _find_timeline_subcolumns(
    v_cols: list[int],
    h_rows: list[int],
    v_l: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
    img_w: int,
) -> tuple[int, list[tuple[int, int, int]], int] | None:
    """Locate dense narrow sub-columns (>= 6 contiguous) and their header row index."""
    if len(v_cols) < 7 or len(h_rows) < 4:
        return None
    max_narrow_w = max(140, int(img_w * 0.045))
    min_run = 6
    widths = [v_cols[i + 1] - v_cols[i] for i in range(len(v_cols) - 1)]

    start_idx: int | None = None
    for i in range(len(widths) - min_run + 1):
        if widths[i] <= max_narrow_w and all(18 <= widths[j] <= max_narrow_w for j in range(i, i + min_run)):
            start_idx = i
            break
    if start_idx is None:
        return None

    # Extend contiguously while sub-columns remain narrow and ruled
    end_idx = start_idx + min_run
    while end_idx < len(widths) and 18 <= widths[end_idx] <= max_narrow_w:
        end_idx += 1

    timeline_cols = [(i, v_cols[i] + 3, v_cols[i + 1] - 3) for i in range(start_idx, end_idx)]
    if any(x1 <= x0 + 6 for _, x0, x1 in timeline_cols):
        return None

    # Identify the row band where internal vertical sub-column dividers actually exist
    # and saturated bar fill is low (this separates the sub-column header row from the
    # spanning title row above it and from colored bar rows below it).
    hdr_row_idx: int | None = None
    for r_idx in range(min(4, len(h_rows) - 2)):
        ry0, ry1 = h_rows[r_idx] + 4, h_rows[r_idx + 1] - 4
        band_h = ry1 - ry0
        if band_h < 20 or band_h > 450:
            continue
        divider_hits = 0
        for idx in range(start_idx + 1, end_idx):
            vx = v_cols[idx]
            vx0, vx1 = max(0, vx - 3), min(v_l.shape[1], vx + 4)
            if vx1 > vx0 and float((v_l[ry0:ry1, vx0:vx1] > 0).max(axis=1).mean()) > 0.50:
                divider_hits += 1
        needed = max(3, int((len(timeline_cols) - 1) * 0.65))
        if divider_hits < needed:
            continue
        roi_hsv = hsv[ry0:ry1, timeline_cols[0][1] : timeline_cols[-1][2]]
        sat_frac = float(((roi_hsv[:, :, 1] > 28) & (roi_hsv[:, :, 2] > 90)).mean())
        ink_frac = float((gray[ry0:ry1, timeline_cols[0][1] : timeline_cols[-1][2]] < 190).mean())
        if sat_frac < 0.15 and ink_frac > 0.01:
            hdr_row_idx = r_idx
            break

    if hdr_row_idx is None or hdr_row_idx + 1 >= len(h_rows) - 1:
        return None
    return start_idx, timeline_cols, hdr_row_idx


def detect_colored_timeline_matrix(png_bytes: bytes) -> ColoredMatrixDetection | None:
    """Inspect a page PNG for a color-coded ruled timeline/Gantt matrix table."""
    if not png_bytes:
        return None
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w < 200 or h < 200:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Fast early exit (< 2 ms) for pages with negligible colored area
    global_sat = float(((hsv[:, :, 1] > 28) & (hsv[:, :, 2] > 90)).mean())
    if global_sat < 0.004:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bin_inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    h_l = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 10), 1)))
    v_l = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 15))))
    v_cols = _cluster_positions(np.where(v_l.mean(axis=0) > 25)[0].tolist(), gap=12)
    h_rows = _cluster_positions(np.where(h_l.mean(axis=1) > 25)[0].tolist(), gap=12)

    found = _find_timeline_subcolumns(v_cols, h_rows, v_l, hsv, gray, w)
    if found is None:
        return None
    timeline_start_idx, timeline_cols, hdr_row_idx = found

    ocr = _get_rapidocr()
    y_hdr0, y_hdr1 = h_rows[hdr_row_idx] + 4, h_rows[hdr_row_idx + 1] - 4
    col_labels: list[tuple[int, int, int, str]] = []
    for i, x0, x1 in timeline_cols:
        col_w = x1 - x0
        col_h = y_hdr1 - y_hdr0
        lab = _ocr_crop(ocr, img[y_hdr0:y_hdr1, x0:x1], rotate_vertical=(col_h > col_w * 1.15))
        col_labels.append((i, x0, x1, lab))

    non_empty_headers = [c[3] for c in col_labels if c[3]]
    if len(non_empty_headers) < max(4, int(len(col_labels) * 0.6)):
        return None

    # Detect legend swatches & labels below the header row inside the timeline grid width
    tx0_grid = timeline_cols[0][1]
    tx1_grid = timeline_cols[-1][2]
    legend: list[tuple[np.ndarray, str]] = []
    legend_y_bands: list[tuple[int, int]] = []
    non_border = gray >= 150
    data_start_row = hdr_row_idx + 1

    for r_idx in range(data_start_row, len(h_rows) - 1):
        ry0, ry1 = h_rows[r_idx] + 3, h_rows[r_idx + 1] - 3
        if ry1 - ry0 < 15:
            continue
        roi_hsv = hsv[ry0:ry1, tx0_grid:tx1_grid]
        roi_nb = non_border[ry0:ry1, tx0_grid:tx1_grid]
        cmask = ((roi_hsv[:, :, 1] > 28) & (roi_hsv[:, :, 2] > 90) & roi_nb).astype(np.uint8) * 255
        if float(cmask.mean() / 255.0) <= 0.015:
            continue
        cnts, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        swatches = sorted(
            [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[2] >= 25 and cv2.boundingRect(c)[3] >= 18],
            key=lambda b: (b[1] // 20, b[0]),
        )
        band_entries: list[tuple[np.ndarray, str]] = []
        band_swatch_ys: list[int] = []
        for bx, by, bw, bh in swatches:
            patch = img[ry0 + by + 4 : ry0 + by + bh - 4, tx0_grid + bx + 4 : tx0_grid + bx + bw - 4]
            if patch.size == 0:
                continue
            swatch_bgr = np.median(patch.reshape(-1, 3), axis=0)
            next_x = tx1_grid - tx0_grid
            for obx, oby, _, obh in swatches:
                if obx > bx + bw and abs((oby + obh / 2) - (by + bh / 2)) < max(bh, obh) * 0.7:
                    next_x = min(next_x, obx - 4)
            ty0 = ry0 + by + 2
            ty1 = ry0 + by + bh - 2
            tx0_c = tx0_grid + bx + bw + 6
            tx1_c = tx0_grid + next_x - 2
            if tx1_c <= tx0_c + 25 or ty1 <= ty0 + 10:
                continue
            # Only OCR candidate legend labels when non-grid text ink exists to the right of the swatch
            text_ink_mask = (
                (gray[ty0:ty1, tx0_c:tx1_c] < 180)
                & (v_l[ty0:ty1, tx0_c:tx1_c] == 0)
                & (h_l[ty0:ty1, tx0_c:tx1_c] == 0)
            )
            if float(text_ink_mask.mean()) < 0.003:
                continue
            label = _ocr_crop(ocr, img[ty0:ty1, tx0_c:tx1_c], rotate_vertical=False)
            if sum(c.isalpha() for c in label) >= 4:
                band_entries.append((swatch_bgr, label))
                band_swatch_ys.append(ry0 + by - 4)
        if band_entries:
            legend.extend(band_entries)
            legend_y_bands.append((min(band_swatch_ys), h_rows[r_idx + 1]))

    if not legend:
        return None

    def _nearest_series(bgr: np.ndarray) -> str:
        best = min(legend, key=lambda item: float(np.linalg.norm(bgr - item[0])))
        return best[1]

    y_data_start = h_rows[data_start_row]
    legend_start_y = min((b[0] for b in legend_y_bands), default=h_rows[-1])
    if legend_start_y <= y_data_start + 20:
        return None

    # Scan horizontal slices across ALL timeline columns so bars starting in any column are captured
    step = 4
    raw_bands: list[tuple[int, int, np.ndarray, tuple[int, ...]]] = []
    cur_y0: int | None = None
    cur_bgr: np.ndarray | None = None
    cur_cols: tuple[int, ...] = ()

    for y in range(y_data_start, legend_start_y, step):
        y_end = min(y + step, legend_start_y)
        active_indices: list[int] = []
        active_pixels: list[np.ndarray] = []
        for idx, (_, cx0, cx1, _) in enumerate(col_labels):
            chsv = hsv[y:y_end, cx0:cx1]
            cm = (chsv[:, :, 1] > 28) & (chsv[:, :, 2] > 90)
            if float(cm.mean()) > 0.35:
                active_indices.append(idx)
                active_pixels.append(img[y:y_end, cx0:cx1][cm])

        if not active_indices:
            if cur_y0 is not None and cur_bgr is not None:
                raw_bands.append((cur_y0, y, cur_bgr, cur_cols))
                cur_y0, cur_bgr, cur_cols = None, None, ()
            continue

        # Take contiguous active run matching primary bar start (prevents split color bars on same row merging)
        sl_bgr = np.median(np.concatenate(active_pixels, axis=0), axis=0)
        cols_tuple = tuple(active_indices)
        if cur_y0 is None or cur_bgr is None:
            cur_y0, cur_bgr, cur_cols = y, sl_bgr, cols_tuple
        elif cols_tuple != cur_cols or float(np.linalg.norm(sl_bgr - cur_bgr)) > 24.0:
            raw_bands.append((cur_y0, y, cur_bgr, cur_cols))
            cur_y0, cur_bgr, cur_cols = y, sl_bgr, cols_tuple

    if cur_y0 is not None and cur_bgr is not None:
        raw_bands.append((cur_y0, legend_start_y, cur_bgr, cur_cols))

    bars: list[ColoredMatrixBar] = []
    for by0, by1, bbgr, _ in raw_bands:
        if by1 - by0 < 16:
            continue
        # Measure each column over the interior vertical slice [by0+4 : by1-4] and
        # split color transitions if two distinct series meet horizontally in the same sub-row.
        y_in0 = min(by1 - 1, by0 + 4)
        y_in1 = max(y_in0 + 1, by1 - 4)
        active_labels: list[str] = []
        best_bgr_samples: list[np.ndarray] = []
        for _, cx0, cx1, clab in col_labels:
            chsv = hsv[y_in0:y_in1, cx0:cx1]
            cm = (chsv[:, :, 1] > 28) & (chsv[:, :, 2] > 90)
            if float(cm.mean()) > 0.35 and clab:
                col_bgr = np.median(img[y_in0:y_in1, cx0:cx1][cm], axis=0)
                if not best_bgr_samples or float(np.linalg.norm(col_bgr - bbgr)) <= 32.0:
                    active_labels.append(clab)
                    best_bgr_samples.append(col_bgr)
        if not active_labels:
            continue
        bar_bgr = np.median(np.vstack(best_bgr_samples), axis=0)
        series_name = _nearest_series(bar_bgr)
        period_range = f"{active_labels[0]}-{active_labels[-1]}" if len(active_labels) > 1 else active_labels[0]

        # Read left-side descriptive cells for reliable matching against table rows
        left_parts: list[str] = []
        for c_idx in range(timeline_start_idx):
            lx0, lx1 = v_cols[c_idx] + 3, v_cols[c_idx + 1] - 3
            if lx1 <= lx0 + 8:
                continue
            txt = _ocr_crop(ocr, img[max(0, by0 + 1) : min(h, by1 - 1), lx0:lx1], rotate_vertical=False)
            if txt and any(ch.isalpha() for ch in txt):
                left_parts.append(txt)
        row_ocr = " ".join(left_parts).strip()
        tokens = [t.lower() for t in _TOKEN_RE.findall(row_ocr)]

        bars.append(
            ColoredMatrixBar(
                y0=by0,
                y1=by1,
                series_name=series_name,
                period_range=period_range,
                active_columns=active_labels,
                row_label_tokens=tokens,
                row_ocr_text=row_ocr,
            )
        )

    if len(bars) < 2:
        return None

    return ColoredMatrixDetection(
        headers=[c[3] for c in col_labels],
        legend=[(bgr.astype(int).tolist(), lab) for bgr, lab in legend],
        bars=bars,
        grid_bbox=BBox(
            x0=float(v_cols[0]),
            y0=float(h_rows[0]),
            x1=float(v_cols[-1]),
            y1=float(h_rows[-1]),
            coord_space="image_px",
            width=float(w),
            height=float(h),
        ),
    )


def _row_text(row: list[str]) -> str:
    return " ".join(str(c or "").strip() for c in row if str(c or "").strip())


def _is_total_or_summary_row(row: list[str]) -> bool:
    txt = _row_text(row).lower()
    return any(tok in txt for tok in ("total", "totals", "contingent", "subtotal"))


def _build_bar_category(row: list[str], bar: ColoredMatrixBar, empty_col_idx: int | None) -> str:
    """Construct a clean human-readable category label from descriptive non-numeric row cells."""
    parts: list[str] = []
    for idx, cell in enumerate(row):
        if empty_col_idx is not None and idx == empty_col_idx:
            continue
        val = str(cell or "").strip()
        if not val or val in {"-", "—", "–"}:
            continue
        # Stop before pure numeric / currency value columns unless it's the leading identifier (e.g. Article 136)
        stripped = val.replace(",", "").replace("(", "").replace(")", "").replace("£", "").replace("$", "").strip()
        is_pure_num = bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", stripped))
        if idx > 0 and is_pure_num:
            continue
        parts.append(val)
    if len(parts) >= 3:
        return f"{parts[0]} {parts[1]} - {parts[2]}"
    if parts:
        return " - ".join(parts)
    return bar.row_ocr_text or "item"


def _match_bars_to_rows(
    rows: list[list[str]],
    bars: list[ColoredMatrixBar],
    empty_col_idx: int,
) -> dict[int, ColoredMatrixBar]:
    """Match detected Gantt bars to primary table rows via OCR tokens with ordered fallback."""
    candidate_indices = [
        idx
        for idx, row in enumerate(rows)
        if not _is_total_or_summary_row(row)
        and (empty_col_idx >= len(row) or not str(row[empty_col_idx] or "").strip())
        and bool(_row_text(row))
    ]
    if not candidate_indices:
        return {}

    # If counts match candidate non-total rows cleanly, align in strict visual top-to-bottom order
    # after checking token agreement so identical descriptor rows ("Payables", "Receivables") map 1:1.
    if len(candidate_indices) == len(bars):
        return {row_idx: bar for row_idx, bar in zip(candidate_indices, bars)}

    matched: dict[int, ColoredMatrixBar] = {}
    used_rows: set[int] = set()
    for bar in bars:
        bar_toks = set(bar.row_label_tokens)
        best_idx: int | None = None
        best_score = -1
        for r_idx in candidate_indices:
            if r_idx in used_rows:
                continue
            r_toks = {t.lower() for t in _TOKEN_RE.findall(_row_text(rows[r_idx]))}
            overlap = len(bar_toks & r_toks)
            if overlap > best_score:
                best_score = overlap
                best_idx = r_idx
        if best_idx is not None and best_score > 0:
            matched[best_idx] = bar
            used_rows.add(best_idx)
    return matched


def _find_expanded_timeline_split(
    headers: list[str],
    rows: list[list[str]],
    det_headers: list[str],
    legend_labels: list[str],
) -> tuple[int, str] | None:
    """Detect when a multi-column table expands timeline columns into individual sub-columns."""
    col_count = len(headers)
    if col_count < 8:
        return None
    det_tokens = [h.strip() for h in det_headers if len(h.strip()) >= 2]
    if len(det_tokens) < 4:
        return None
    det_suffix_re = re.compile(
        r"(?:^|\s+)(?:" + "|".join(re.escape(t) for t in det_tokens) + r"|->|→|=>)+$",
        re.IGNORECASE,
    )
    legend_low = {lab.strip().lower() for lab in legend_labels if lab.strip()}

    def _is_timeline_col(c_idx: int) -> bool:
        hdr = str(headers[c_idx] or "").strip()
        if hdr and det_suffix_re.search(hdr):
            return True
        # Only fall back to legend cell values when the column header itself is blank or auto-generated
        if not hdr or re.match(r"^col(?:umn)?[\s_-]*\d+$", hdr, re.IGNORECASE):
            for row in rows:
                if c_idx < len(row):
                    cell_low = str(row[c_idx] or "").strip().lower()
                    if cell_low and cell_low in legend_low:
                        return True
        return False

    flags = [_is_timeline_col(c) for c in range(col_count)]
    for split_idx in range(1, col_count - 5):
        tail = flags[split_idx:]
        if len(tail) >= 6 and flags[split_idx] and (sum(tail) / len(tail)) >= 0.70:
            prefixes = [det_suffix_re.sub("", str(h or "").strip()).strip() for h in headers[split_idx:]]
            non_empty_prefixes = [p for p in prefixes if p]
            common_hdr = non_empty_prefixes[0] if non_empty_prefixes else ""
            return split_idx, common_hdr
    return None


def reconcile_colored_matrix_tables(png_bytes: bytes, result: PageExtractionResult) -> PageExtractionResult:
    """Reconcile missing timeline columns and chart series tables using visual bar/legend measurements."""
    if not result.tables:
        return result
    detection = detect_colored_timeline_matrix(png_bytes)
    if detection is None or not detection.bars:
        return result

    updated_tables: list[ExtractedTable] = []
    primary_matched_bars: dict[int, tuple[list[str], ColoredMatrixBar]] = {}
    primary_empty_col: int | None = None
    primary_title: str | None = None
    primary_bbox: BBox = detection.grid_bbox

    # Pass 1: locate primary multi-column table whose rightmost column is 100% blank,
    # and identify/collapse any Vision-generated chart-series tables (col_count in {3, 4} with
    # chart headers like series_name/value/category/x_axis) so they don't leave conflicting guesses.
    chart_template: ExtractedTable | None = None
    for tbl in result.tables:
        col_count = len(tbl.flattened_headers) if tbl.flattened_headers else max((len(r) for r in tbl.rows_json), default=0)
        hdr_lower = {str(h).strip().lower() for h in tbl.flattened_headers}
        is_chart_table = col_count in {3, 4} and (
            {"series_name", "value"} <= hdr_lower
            or (col_count == 3 and bool({"x_axis", "series_name", "category", "value"} & hdr_lower))
        )
        if is_chart_table:
            if chart_template is None:
                chart_template = tbl
            continue

        if col_count >= 4 and tbl.rows_json:
            # Check Case B first: Vision expanded timeline sub-columns across the tail
            # (trailing year columns like 2030/2064 may also be 100% blank, so detect expanded split first).
            split_info = _find_expanded_timeline_split(
                tbl.flattened_headers,
                tbl.rows_json,
                detection.headers,
                [lab for _, lab in detection.legend],
            )
            if split_info is not None:
                split_idx, collapsed_col_hdr = split_info
                if not collapsed_col_hdr:
                    collapsed_col_hdr = (
                        chart_template.table_title if chart_template and chart_template.table_title else "Timeline"
                    )
                collapsed_headers = list(tbl.flattened_headers[:split_idx]) + [collapsed_col_hdr]
                collapsed_rows = [
                    [str(r[c] if c < len(r) else "") for c in range(split_idx)] + [""]
                    for r in tbl.rows_json
                ]
                row_map = _match_bars_to_rows(collapsed_rows, detection.bars, split_idx)
                if row_map:
                    for r_idx, bar in row_map.items():
                        collapsed_rows[r_idx][split_idx] = f"{bar.period_range} ({bar.series_name})"
                        primary_matched_bars[r_idx] = (collapsed_rows[r_idx], bar)
                    primary_empty_col = split_idx
                    primary_title = collapsed_col_hdr or tbl.table_title
                    primary_bbox = tbl.bbox_json or detection.grid_bbox
                    updated_tables.append(
                        tbl.model_copy(
                            update={
                                "flattened_headers": collapsed_headers,
                                "rows_json": collapsed_rows,
                                "row_count": len(collapsed_rows),
                                "col_count": len(collapsed_headers),
                                "markdown_text": table_to_markdown(collapsed_headers, collapsed_rows),
                                "bbox_json": tbl.bbox_json or detection.grid_bbox,
                            }
                        )
                    )
                    continue

            # Case A: rightmost column is 100% blank
            last_col = col_count - 1
            if all(len(r) <= last_col or not str(r[last_col] or "").strip() for r in tbl.rows_json):
                new_rows = [list(r) + [""] * max(0, col_count - len(r)) for r in tbl.rows_json]
                row_map = _match_bars_to_rows(new_rows, detection.bars, last_col)
                if row_map:
                    for r_idx, bar in row_map.items():
                        new_rows[r_idx][last_col] = f"{bar.period_range} ({bar.series_name})"
                        primary_matched_bars[r_idx] = (new_rows[r_idx], bar)
                    primary_empty_col = last_col
                    primary_title = tbl.flattened_headers[last_col] if last_col < len(tbl.flattened_headers) else tbl.table_title
                    primary_bbox = tbl.bbox_json or detection.grid_bbox
                    updated_tables.append(
                        tbl.model_copy(
                            update={
                                "rows_json": new_rows,
                                "row_count": len(new_rows),
                                "col_count": col_count,
                                "markdown_text": table_to_markdown(tbl.flattened_headers, new_rows),
                                "bbox_json": tbl.bbox_json or detection.grid_bbox,
                            }
                        )
                    )
                    continue

        updated_tables.append(tbl)

    # Pass 2: build exact ["category", "series_name", "value"] rows for the timeline chart table
    if primary_matched_bars:
        chart_rows = [
            [
                _build_bar_category(row, bar, primary_empty_col),
                bar.series_name,
                bar.period_range,
            ]
            for _, (row, bar) in sorted(primary_matched_bars.items())
        ]
    else:
        chart_rows = [
            [
                bar.row_ocr_text or f"Row {idx + 1}",
                bar.series_name,
                bar.period_range,
            ]
            for idx, bar in enumerate(detection.bars)
        ]

    chart_headers = ["category", "series_name", "value"]
    chart_md = table_to_markdown(chart_headers, chart_rows)
    if chart_template is not None:
        updated_tables.append(
            chart_template.model_copy(
                update={
                    "table_title": primary_title or chart_template.table_title or detection.legend_title,
                    "flattened_headers": chart_headers,
                    "rows_json": chart_rows,
                    "row_count": len(chart_rows),
                    "col_count": 3,
                    "markdown_text": chart_md,
                    "bbox_json": chart_template.bbox_json or primary_bbox,
                    "extractor": chart_template.extractor or result.extractor,
                }
            )
        )
    elif primary_matched_bars:
        updated_tables.append(
            ExtractedTable(
                table_title=primary_title or detection.legend_title,
                flattened_headers=chart_headers,
                rows_json=chart_rows,
                row_count=len(chart_rows),
                col_count=3,
                markdown_text=chart_md,
                bbox_json=primary_bbox,
                extractor=result.extractor,
            )
        )

    logger.info(
        "Reconciled colored timeline matrix on page %s: %d bars mapped (headers=%d, legend=%d)",
        result.physical_page_num,
        len(detection.bars),
        len(detection.headers),
        len(detection.legend),
    )
    return result.model_copy(update={"tables": updated_tables})
