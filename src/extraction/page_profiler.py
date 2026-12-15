"""R03: PyMuPDF physical page profiler, orientation detector, and page_manifest pre-commit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import cv2
import numpy as np
import psycopg
import pymupdf
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.intake.malware_scanner import MalwareScanError, ScanReceipt
from src.telemetry import StageTimer, TelemetryLogger

PageType = Literal["digital", "scanned", "vector_outlined", "hybrid"]
CanonicalRegionType = Literal[
    "native_prose",
    "vector_outlined_text",
    "ruled_table",
    "borderless_shaded_table",
    "chart_or_figure",
    "embedded_raster_text",
    "header_footer_footnote",
]


class CanonicalRegion(BaseModel):
    """Pre-identified canonical layout object within a page normalized to [0, 1]."""

    region_id: str
    region_type: CanonicalRegionType
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    recommended_parser: Literal[
        "pymupdf",
        "docling_fast",
        "docling_table",
        "azure_layout",
        "vision_llm",
        "strip_ocr",
    ]
    fallback_chain: list[str] = Field(default_factory=list)
    signals: dict[str, Any] = Field(default_factory=dict)


class PageProfile(BaseModel):
    """Measured physical signals and canonical layout regions for a single PDF page (1-indexed)."""

    physical_page_num: int = Field(ge=1)
    page_type: PageType
    native_text_chars: int = Field(ge=0)
    vector_drawing_count: int = Field(ge=0)
    embedded_image_area_ratio: float = Field(ge=0.0, le=1.0)
    text_column_count: int = Field(ge=0)
    orientation_angle: Literal[0, 90, 180, 270] = 0
    mixed_native_image: bool = False
    has_table_signals: bool = False
    canonical_objects: list[CanonicalRegion] = Field(default_factory=list)
    status: str = "pending"


class DocumentProfile(BaseModel):
    """Full document profiling summary across 1..N physical pages."""

    physical_page_count: int = Field(ge=0)
    pages: list[PageProfile]


def _rect_union_area(rects: list[tuple[float, float, float, float]]) -> float:
    """Compute exact 2D union area of axis-aligned rectangles (x0, y0, x1, y1)."""
    valid = [(x0, y0, x1, y1) for x0, y0, x1, y1 in rects if x1 > x0 and y1 > y0]
    if not valid:
        return 0.0

    xs = sorted({x for r in valid for x in (r[0], r[2])})
    total_area = 0.0
    for i in range(len(xs) - 1):
        x_left, x_right = xs[i], xs[i + 1]
        width = x_right - x_left
        if width <= 0:
            continue
        y_intervals = sorted(
            (r[1], r[3]) for r in valid if r[0] <= x_left and r[2] >= x_right
        )
        if not y_intervals:
            continue
        merged_height = 0.0
        cur_start, cur_end = y_intervals[0]
        for y0, y1 in y_intervals[1:]:
            if y0 <= cur_end:
                cur_end = max(cur_end, y1)
            else:
                merged_height += cur_end - cur_start
                cur_start, cur_end = y0, y1
        merged_height += cur_end - cur_start
        total_area += width * merged_height
    return total_area


def _estimate_text_columns(page: pymupdf.Page) -> int:
    """Estimate number of distinct text columns from PyMuPDF text blocks."""
    page_width = float(page.rect.width)
    if page_width <= 0:
        return 0

    narrow_spans: list[tuple[float, float]] = []
    has_wide_block = False

    for block in page.get_text("blocks"):
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        text = str(block[4] or "")
        if len("".join(text.split())) < 3:
            continue
        x0, _, x1, _ = float(block[0]), float(block[1]), float(block[2]), float(block[3])
        width = max(0.0, x1 - x0)
        if width <= 0:
            continue
        if width > page_width * 0.62:
            has_wide_block = True
        else:
            narrow_spans.append((x0, x1))

    if not narrow_spans:
        return 1 if has_wide_block else 0

    # Cluster narrow spans by horizontal overlap
    narrow_spans.sort(key=lambda s: s[0])
    clusters: list[list[float]] = []
    for x0, x1 in narrow_spans:
        placed = False
        for cluster in clusters:
            c0, c1 = cluster[0], cluster[1]
            overlap = min(c1, x1) - max(c0, x0)
            min_w = min(c1 - c0, x1 - x0)
            if overlap > 0.2 * min_w:
                cluster[0] = min(c0, x0)
                cluster[1] = max(c1, x1)
                placed = True
                break
        if not placed:
            clusters.append([x0, x1])
    return max(1, len(clusters))


def _render_gray_thumb(page: pymupdf.Page, dpi: int = 72) -> np.ndarray | None:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return None
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def _detect_orientation_angle(
    page: pymupdf.Page,
    native_text_chars: int,
    gray_thumb: np.ndarray | None = None,
) -> tuple[Literal[0, 90, 180, 270], np.ndarray | None]:
    """Detect page orientation (0, 90, 180, 270) via metadata, text direction, and thumbnail projection."""
    meta_rot = int(page.rotation or 0) % 360
    if meta_rot in (90, 180, 270):
        return meta_rot, gray_thumb  # type: ignore[return-value]

    # Check native text line direction vectors if native text is present
    if native_text_chars >= 20:
        text_dict = page.get_text("dict")
        dir_counts: dict[Literal[0, 90, 180, 270], int] = {0: 0, 90: 0, 180: 0, 270: 0}
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                dx, dy = line.get("dir", (1.0, 0.0))
                chars = sum(len(span.get("text", "").strip()) for span in line.get("spans", []))
                if chars == 0:
                    continue
                if abs(dx) >= abs(dy):
                    angle: Literal[0, 90, 180, 270] = 0 if dx >= 0 else 180
                else:
                    angle = 90 if dy > 0 else 270
                dir_counts[angle] += chars
        best_angle = max(dir_counts, key=lambda k: dir_counts[k])
        if dir_counts[best_angle] > 0 and best_angle != 0:
            return best_angle, gray_thumb

    # Render low-DPI grayscale thumbnail to detect sideways scanned pages (90 vs 0)
    if gray_thumb is None and native_text_chars < 20:
        gray_thumb = _render_gray_thumb(page)
    if gray_thumb is not None:
        ink = (gray_thumb < 220).astype(np.float32)
        if float(ink.mean()) > 0.003:
            row_profile = ink.mean(axis=1)
            col_profile = ink.mean(axis=0)
            row_var = float(np.var(row_profile))
            col_var = float(np.var(col_profile))
            if col_var > max(row_var * 1.65, 1e-6):
                return 90, gray_thumb
    return 0, gray_thumb


def _cluster_1d(vals: list[float], tol: float = 6.0) -> list[float]:
    if not vals:
        return []
    ordered = sorted(vals)
    clusters: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _detect_vector_table_grid(drawings: list[dict[str, Any]], page_w: float, page_h: float) -> bool:
    """Detect orthogonal vector horizontal/vertical ruling lines forming a tabular grid."""
    if not drawings or page_w <= 0 or page_h <= 0:
        return False

    min_h_len = max(40.0, page_w * 0.12)
    min_v_len = max(18.0, page_h * 0.025)
    h_ys: list[float] = []
    v_xs: list[float] = []

    for d in drawings:
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                dx = abs(float(p2.x) - float(p1.x))
                dy = abs(float(p2.y) - float(p1.y))
                if dy <= 2.0 and dx >= min_h_len:
                    h_ys.append((float(p1.y) + float(p2.y)) * 0.5)
                elif dx <= 2.0 and dy >= min_v_len:
                    v_xs.append((float(p1.x) + float(p2.x)) * 0.5)
            elif kind == "re":
                rect = item[1]
                rw = float(rect.width)
                rh = float(rect.height)
                # Ignore filled solid rectangles (e.g., chart bars or shading fills without stroke)
                if d.get("fill") is not None and d.get("color") is None:
                    continue
                if rw >= min_h_len and rh >= min_v_len:
                    h_ys.extend([float(rect.y0), float(rect.y1)])
                    v_xs.extend([float(rect.x0), float(rect.x1)])
                elif rw >= min_h_len and rh <= 4.0:
                    h_ys.append((float(rect.y0) + float(rect.y1)) * 0.5)
                elif rh >= min_v_len and rw <= 4.0:
                    v_xs.append((float(rect.x0) + float(rect.x1)) * 0.5)

    h_clusters = _cluster_1d(h_ys, tol=5.0)
    v_clusters = _cluster_1d(v_xs, tol=6.0)
    return (len(h_clusters) >= 3 and len(v_clusters) >= 2) or (
        len(h_clusters) >= 2 and len(v_clusters) >= 3
    )


def _detect_native_table_alignment(page: pymupdf.Page) -> bool:
    """Detect borderless native-text tables via multi-row aligned cell columns."""
    words = page.get_text("words")
    if not words:
        return False

    rows: dict[int, list[tuple[float, float, str]]] = {}
    for w in words:
        x0, y0, x1, y1, text = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])
        if not text.strip():
            continue
        row_key = round(((y0 + y1) * 0.5) / 4.0)
        rows.setdefault(row_key, []).append((x0, x1, text))

    multi_col_3plus = 0
    two_col_numeric = 0
    for row_key in sorted(rows):
        row_words = sorted(rows[row_key], key=lambda item: item[0])
        if len(row_words) < 2:
            continue
        # Split row words into column segments separated by >= 18pt horizontal gaps
        segments: list[list[tuple[float, float, str]]] = [[row_words[0]]]
        for item in row_words[1:]:
            prev_x1 = segments[-1][-1][1]
            if item[0] - prev_x1 >= 18.0:
                segments.append([item])
            else:
                segments[-1].append(item)

        if len(segments) >= 3:
            # Exclude sparse page headers/footers with many prose words
            avg_words = sum(len(seg) for seg in segments) / len(segments)
            if avg_words <= 4.0:
                multi_col_3plus += 1
        elif len(segments) == 2 and len(segments[0]) <= 5 and len(segments[1]) <= 3:
            right_text = " ".join(w[2] for w in segments[1])
            if any(ch.isdigit() for ch in right_text):
                two_col_numeric += 1

    return multi_col_3plus >= 3 or two_col_numeric >= 4


def _detect_raster_table_grid(gray_thumb: np.ndarray | None) -> bool:
    """Detect scanned grid tables on a 72-DPI grayscale thumbnail while ignoring solid chart bars."""
    if gray_thumb is None or gray_thumb.size == 0:
        return False
    h, w = gray_thumb.shape[:2]
    if h < 40 or w < 40:
        return False

    binary = (gray_thumb < 200).astype(np.uint8) * 255
    # Suppress thick solid blocks (chart bars/photos >= 8x8 px) while retaining thin ruling lines
    solid_blobs = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((8, 8), np.uint8))
    thin_ink = cv2.subtract(binary, solid_blobs)

    h_len = max(20, w // 12)
    v_len = max(18, h // 22)
    h_lines = cv2.morphologyEx(thin_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    v_lines = cv2.morphologyEx(thin_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))

    grid_mask = cv2.dilate(cv2.add(h_lines, v_lines), np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < w * 0.15 or ch < 24:
            continue
        roi_h = h_lines[y : y + ch, x : x + cw]
        roi_v = v_lines[y : y + ch, x : x + cw]
        ys_proj = np.where(roi_h.mean(axis=1) > 40)[0]
        xs_proj = np.where(roi_v.mean(axis=0) > 40)[0]
        row_bounds = _cluster_1d([float(v) for v in ys_proj], tol=5.0)
        col_bounds = _cluster_1d([float(v) for v in xs_proj], tol=6.0)
        if (len(row_bounds) >= 3 and len(col_bounds) >= 2) or (
            len(row_bounds) >= 2 and len(col_bounds) >= 3
        ):
            return True
    return False


def _clamp_norm_box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    nx0 = max(0.0, min(1.0, min(x0, x1)))
    ny0 = max(0.0, min(1.0, min(y0, y1)))
    nx1 = max(0.0, min(1.0, max(x0, x1)))
    ny1 = max(0.0, min(1.0, max(y0, y1)))
    return [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)]


def _extract_vector_table_bboxes(
    drawings: list[dict[str, Any]],
    page_w: float,
    page_h: float,
) -> list[tuple[float, float, float, float]]:
    """Return bounding boxes (in PDF points) for intersecting vector table grids."""
    if not drawings or page_w <= 0 or page_h <= 0:
        return []
    min_h_len = max(40.0, page_w * 0.12)
    min_v_len = max(18.0, page_h * 0.025)
    h_segs: list[tuple[float, float, float]] = []
    v_segs: list[tuple[float, float, float]] = []
    for d in drawings:
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                dx = abs(float(p2.x) - float(p1.x))
                dy = abs(float(p2.y) - float(p1.y))
                if dy <= 2.0 and dx >= min_h_len:
                    h_segs.append((min(float(p1.x), float(p2.x)), (float(p1.y) + float(p2.y)) * 0.5, max(float(p1.x), float(p2.x))))
                elif dx <= 2.0 and dy >= min_v_len:
                    v_segs.append(((float(p1.x) + float(p2.x)) * 0.5, min(float(p1.y), float(p2.y)), max(float(p1.y), float(p2.y))))
            elif kind == "re":
                if d.get("fill") is not None and d.get("color") is None:
                    continue
                rect = item[1]
                rw, rh = float(rect.width), float(rect.height)
                if rw >= min_h_len and rh >= min_v_len:
                    h_segs.append((float(rect.x0), float(rect.y0), float(rect.x1)))
                    h_segs.append((float(rect.x0), float(rect.y1), float(rect.x1)))
                    v_segs.append((float(rect.x0), float(rect.y0), float(rect.y1)))
                    v_segs.append((float(rect.x1), float(rect.y0), float(rect.y1)))
                elif rw >= min_h_len and rh <= 4.0:
                    h_segs.append((float(rect.x0), (float(rect.y0) + float(rect.y1)) * 0.5, float(rect.x1)))
                elif rh >= min_v_len and rw <= 4.0:
                    v_segs.append(((float(rect.x0) + float(rect.x1)) * 0.5, float(rect.y0), float(rect.y1)))
    h_clusters = _cluster_1d([s[1] for s in h_segs], tol=5.0)
    v_clusters = _cluster_1d([s[0] for s in v_segs], tol=6.0)
    if not ((len(h_clusters) >= 3 and len(v_clusters) >= 2) or (len(h_clusters) >= 2 and len(v_clusters) >= 3)):
        return []
    x0 = min(s[0] for s in h_segs) if h_segs else min(v_clusters)
    x1 = max(s[2] for s in h_segs) if h_segs else max(v_clusters)
    y0 = min(s[1] for s in v_segs) if v_segs else min(h_clusters)
    y1 = max(s[2] for s in v_segs) if v_segs else max(h_clusters)
    return [(x0, y0, x1, y1)]


def _extract_borderless_shaded_table_bboxes(
    page: pymupdf.Page,
    drawings: list[dict[str, Any]],
    gray_thumb: np.ndarray | None,
    page_w: float,
    page_h: float,
) -> list[tuple[float, float, float, float]]:
    """Detect horizontally divided or light-shaded row bands without vertical grid strokes."""
    if page_w <= 0 or page_h <= 0:
        return []
    shaded_rects: list[tuple[float, float, float, float]] = []
    horiz_rules_y: list[tuple[float, float, float]] = []
    for d in drawings:
        fill = d.get("fill")
        rect = d.get("rect")
        if fill is not None and rect is not None and len(fill) == 3:
            lum = 0.299 * float(fill[0]) + 0.587 * float(fill[1]) + 0.114 * float(fill[2])
            rw, rh = float(rect.width), float(rect.height)
            # Light grey/blue row or sidebar fills spanning a meaningful area (exclude full-page white bg)
            if 0.72 <= lum <= 0.97 and rw >= page_w * 0.15 and 12.0 <= rh <= page_h * 0.75 and rw < page_w * 0.98:
                shaded_rects.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
        for item in d.get("items", []):
            if item[0] == "l":
                p1, p2 = item[1], item[2]
                dx = abs(float(p2.x) - float(p1.x))
                dy = abs(float(p2.y) - float(p1.y))
                if dy <= 2.0 and dx >= page_w * 0.30:
                    horiz_rules_y.append((min(float(p1.x), float(p2.x)), (float(p1.y) + float(p2.y)) * 0.5, max(float(p1.x), float(p2.x))))

    if len(shaded_rects) >= 2 or (len(horiz_rules_y) >= 2 and len(shaded_rects) >= 1):
        xs = [r[0] for r in shaded_rects] + [r[2] for r in shaded_rects] + [h[0] for h in horiz_rules_y] + [h[2] for h in horiz_rules_y]
        ys = [r[1] for r in shaded_rects] + [r[3] for r in shaded_rects] + [h[1] for h in horiz_rules_y]
        return [(min(xs), min(ys), max(xs), max(ys))]

    if len(horiz_rules_y) >= 3:
        ys = [h[1] for h in horiz_rules_y]
        xs0 = [h[0] for h in horiz_rules_y]
        xs1 = [h[2] for h in horiz_rules_y]
        return [(min(xs0), min(ys), max(xs1), max(ys))]

    if gray_thumb is not None and gray_thumb.size > 0:
        # Check for raster light-shaded rows / divider bands in thumbnails
        gh, gw = gray_thumb.shape[:2]
        shaded_mask = ((gray_thumb >= 205) & (gray_thumb <= 246)).astype(np.uint8)
        row_shade = shaded_mask.mean(axis=1)
        band_rows = np.where(row_shade >= 0.25)[0]
        if len(band_rows) >= max(12, int(gh * 0.04)):
            y0 = float(band_rows[0]) * page_h / gh
            y1 = float(band_rows[-1] + 1) * page_h / gh
            if y1 - y0 >= page_h * 0.10:
                return [(page_w * 0.05, y0, page_w * 0.95, y1)]
    return []


def _classify_vector_drawings_profile(
    drawings: list[dict[str, Any]],
    page_w: float,
    page_h: float,
) -> dict[str, Any]:
    """Distinguish tiny glyph-sized outlined vector paths from larger vector chart bars/curves."""
    if not drawings or page_w <= 0 or page_h <= 0:
        return {"glyph_paths": 0, "chart_shapes": 0, "chart_bboxes": []}

    glyph_paths = 0
    chart_shapes = 0
    chart_rects: list[tuple[float, float, float, float]] = []
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        rw, rh = float(rect.width), float(rect.height)
        cy = (float(rect.y0) + float(rect.y1)) * 0.5
        # Ignore small bullet/UI icons (<= 26pt) and top/bottom running-header/footer badges
        in_margin_band = cy <= page_h * 0.08 or cy >= page_h * 0.92
        has_curve = any(it[0] in {"c", "qu"} for it in d.get("items", []))
        fill = d.get("fill")
        is_dark_or_colored_fill = (
            fill is not None
            and len(fill) == 3
            and (0.299 * float(fill[0]) + 0.587 * float(fill[1]) + 0.114 * float(fill[2])) < 0.72
        )
        # Small paths (< 22pt tall, < 40pt wide) represent vector-outlined text glyphs or tiny icons
        if rh <= 22.0 and rw <= 40.0 and not is_dark_or_colored_fill:
            glyph_paths += 1
        elif in_margin_band or (rw <= 26.0 and rh <= 26.0):
            continue
        elif (is_dark_or_colored_fill and rw >= 12.0 and rh >= 14.0 and rw < page_w * 0.92 and rh < page_h * 0.92) or (
            has_curve and (rw >= 32.0 or rh >= 32.0)
        ):
            chart_shapes += 1
            chart_rects.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))

    chart_bboxes: list[tuple[float, float, float, float]] = []
    if chart_shapes >= 4 and chart_rects:
        chart_bboxes.append(
            (
                min(r[0] for r in chart_rects),
                min(r[1] for r in chart_rects),
                max(r[2] for r in chart_rects),
                max(r[3] for r in chart_rects),
            )
        )
    return {
        "glyph_paths": glyph_paths,
        "chart_shapes": chart_shapes,
        "chart_bboxes": chart_bboxes,
    }


def _extract_canonical_objects(
    page: pymupdf.Page,
    *,
    page_num: int,
    page_type: PageType,
    drawings: list[dict[str, Any]],
    native_text_chars: int,
    embedded_image_area_ratio: float,
    has_table_signals: bool,
    gray_thumb: np.ndarray | None,
) -> list[CanonicalRegion]:
    """Deterministically pre-identify canonical layout objects and map them to capable parsers."""
    page_rect = page.rect
    page_w = float(page_rect.width) or 1.0
    page_h = float(page_rect.height) or 1.0
    regions: list[CanonicalRegion] = []
    idx = 0

    def _add(
        rtype: CanonicalRegionType,
        box_pts: tuple[float, float, float, float],
        parser: str,
        fallback: list[str],
        signals: dict[str, Any],
    ) -> None:
        nonlocal idx
        idx += 1
        regions.append(
            CanonicalRegion(
                region_id=f"p{page_num}_r{idx}",
                region_type=rtype,
                bbox_norm=_clamp_norm_box(
                    box_pts[0] / page_w,
                    box_pts[1] / page_h,
                    box_pts[2] / page_w,
                    box_pts[3] / page_h,
                ),
                recommended_parser=parser,  # type: ignore[arg-type]
                fallback_chain=fallback,
                signals=signals,
            )
        )

    # 1. Ruled tables (vector or raster grids)
    v_tables = _extract_vector_table_bboxes(drawings, page_w, page_h)
    for tb in v_tables:
        _add(
            "ruled_table",
            tb,
            "pymupdf" if page_type == "digital" else "docling_table",
            ["azure_layout", "docling_table", "vision_llm"],
            {"source": "vector_grid"},
        )

    # 2. Borderless / shaded tables
    b_tables = _extract_borderless_shaded_table_bboxes(page, drawings, gray_thumb, page_w, page_h)
    for bt in b_tables:
        _add(
            "borderless_shaded_table",
            bt,
            "docling_table" if page_type != "digital" else "pymupdf",
            ["azure_layout", "docling_table", "strip_ocr", "vision_llm"],
            {"source": "shaded_or_horizontally_ruled"},
        )

    # 3. Vector chart shapes vs vector-outlined text glyphs
    vec_info = _classify_vector_drawings_profile(drawings, page_w, page_h)
    for cb in vec_info["chart_bboxes"]:
        _add(
            "chart_or_figure",
            cb,
            "vision_llm",
            ["azure_layout", "vision_llm"],
            {"chart_shapes": vec_info["chart_shapes"]},
        )

    # 4. Embedded raster images (figures / charts / scanned inserts)
    for img_info in page.get_image_info(xrefs=True):
        bbox = img_info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        r = pymupdf.Rect(bbox) & page_rect
        if r.is_empty:
            continue
        area_frac = float(r.get_area()) / (page_w * page_h)
        if area_frac < 0.015:
            continue
        is_likely_chart = False
        if gray_thumb is not None and gray_thumb.size > 0:
            gh, gw = gray_thumb.shape[:2]
            gx0 = max(0, min(gw, int(r.x0 / page_w * gw)))
            gy0 = max(0, min(gh, int(r.y0 / page_h * gh)))
            gx1 = max(gx0 + 1, min(gw, int(r.x1 / page_w * gw)))
            gy1 = max(gy0 + 1, min(gh, int(r.y1 / page_h * gh)))
            roi = (gray_thumb[gy0:gy1, gx0:gx1] < 200).astype(np.uint8)
            solid = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            if float(solid.mean()) > 0.04:
                is_likely_chart = True
        if is_likely_chart and page_type != "hybrid":
            _add(
                "chart_or_figure",
                (float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                "vision_llm",
                ["docling_table", "vision_llm"],
                {"area_ratio": round(area_frac, 4)},
            )
        else:
            _add(
                "embedded_raster_text",
                (float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                "docling_table" if has_table_signals else "docling_fast",
                ["azure_layout", "strip_ocr", "vision_llm"],
                {"area_ratio": round(area_frac, 4)},
            )

    # 5. Native text prose and margin headers/footers/footnotes
    if native_text_chars > 0:
        prose_rects: list[tuple[float, float, float, float]] = []
        margin_rects: list[tuple[float, float, float, float]] = []
        for block in page.get_text("blocks"):
            if len(block) < 7 or block[6] != 0:
                continue
            txt = str(block[4] or "").strip()
            if not txt:
                continue
            bx0, by0, bx1, by1 = float(block[0]), float(block[1]), float(block[2]), float(block[3])
            if by1 <= page_h * 0.07 or by0 >= page_h * 0.90:
                margin_rects.append((bx0, by0, bx1, by1))
            else:
                prose_rects.append((bx0, by0, bx1, by1))
        if prose_rects:
            _add(
                "native_prose",
                (
                    min(r[0] for r in prose_rects),
                    min(r[1] for r in prose_rects),
                    max(r[2] for r in prose_rects),
                    max(r[3] for r in prose_rects),
                ),
                "pymupdf",
                ["docling_fast", "vision_llm"],
                {"native_chars": native_text_chars},
            )
        for mr in margin_rects[:2]:
            _add(
                "header_footer_footnote",
                mr,
                "pymupdf",
                ["strip_ocr"],
                {"native": True},
            )
    elif page_type == "vector_outlined" or vec_info["glyph_paths"] >= 30:
        _add(
            "vector_outlined_text",
            (page_w * 0.04, page_h * 0.04, page_w * 0.96, page_h * 0.96),
            "docling_table" if has_table_signals or b_tables else "docling_fast",
            ["azure_layout", "docling_table", "strip_ocr", "vision_llm"],
            {"glyph_paths": vec_info["glyph_paths"], "borderless_table": bool(b_tables)},
        )
    elif not regions and (embedded_image_area_ratio > 0.01 or gray_thumb is not None):
        _add(
            "embedded_raster_text",
            (page_w * 0.03, page_h * 0.03, page_w * 0.97, page_h * 0.97),
            "docling_table" if has_table_signals else "docling_fast",
            ["azure_layout", "docling_table", "strip_ocr", "vision_llm"],
            {"full_page_scan": True},
        )

    regions.sort(key=lambda r: (r.bbox_norm[1], r.bbox_norm[0]))
    return regions


def _detect_has_table_signals(
    page: pymupdf.Page,
    *,
    drawings: list[dict[str, Any]],
    native_text_chars: int,
    embedded_image_area_ratio: float,
    gray_thumb: np.ndarray | None,
) -> bool:
    """Domain-agnostic table detector across vector grids, aligned native text, and scanned grids."""
    rect = page.rect
    if _detect_vector_table_grid(drawings, float(rect.width), float(rect.height)):
        return True
    if native_text_chars >= 20 and _detect_native_table_alignment(page):
        return True
    if embedded_image_area_ratio > 0.05:
        thumb = gray_thumb if gray_thumb is not None else _render_gray_thumb(page)
        if _detect_raster_table_grid(thumb):
            return True
    return False


def _compute_image_area_ratio(page: pymupdf.Page) -> float:
    """Measure ratio of embedded raster image union area to physical page area."""
    page_rect = page.rect
    page_area = float(page_rect.get_area())
    if page_area <= 0:
        return 0.0

    clipped_rects: list[tuple[float, float, float, float]] = []
    for info in page.get_image_info(xrefs=True):
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        r = pymupdf.Rect(bbox) & page_rect
        if not r.is_empty and r.get_area() > 0:
            clipped_rects.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))

    if not clipped_rects:
        for img in page.get_images(full=True):
            xref = img[0]
            for r in page.get_image_rects(xref):
                clipped = r & page_rect
                if not clipped.is_empty and clipped.get_area() > 0:
                    clipped_rects.append(
                        (float(clipped.x0), float(clipped.y0), float(clipped.x1), float(clipped.y1))
                    )

    if not clipped_rects:
        return 0.0

    union_area = _rect_union_area(clipped_rects)
    ratio = union_area / page_area
    if math.isnan(ratio) or math.isinf(ratio):
        return 0.0
    return min(1.0, max(0.0, round(ratio, 6)))


class PageProfiler:
    """R03: Measures per-page PDF signals and pre-commits 1..N rows into page_manifest."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry

    def profile_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        scan_receipt: ScanReceipt | None = None,
        source_id: UUID | None = None,
        conn: psycopg.Connection | None = None,
    ) -> DocumentProfile:
        """Profile all physical pages of a PDF byte stream after optional scan-receipt validation."""
        if scan_receipt is not None and scan_receipt.verdict != "CLEAN":
            raise MalwareScanError(
                f"Refusing to open PDF with PyMuPDF; scan verdict is {scan_receipt.verdict}"
            )

        timer = StageTimer()
        with timer:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                profiles = self._profile_doc(doc)
            finally:
                doc.close()

        result = DocumentProfile(physical_page_count=len(profiles), pages=profiles)

        if conn is not None and source_id is not None:
            precommit_page_manifest(conn, source_id, result.pages)

        if self.telemetry is not None:
            self.telemetry.log_call(
                stage="page_profiler",
                provider="pymupdf",
                model=f"pymupdf-{pymupdf.__version__}",
                source_id=source_id,
                call_count=result.physical_page_count,
                latency_ms=timer.latency_ms,
                conn=conn,
            )

        return result

    def profile_pdf_file(
        self,
        pdf_path: Path | str,
        *,
        scan_receipt: ScanReceipt | None = None,
        source_id: UUID | None = None,
        conn: psycopg.Connection | None = None,
    ) -> DocumentProfile:
        """Read a clean PDF file from disk and profile all 1..N physical pages."""
        return self.profile_pdf_bytes(
            Path(pdf_path).read_bytes(),
            scan_receipt=scan_receipt,
            source_id=source_id,
            conn=conn,
        )

    def _profile_doc(self, doc: pymupdf.Document) -> list[PageProfile]:
        profiles: list[PageProfile] = []
        for idx in range(len(doc)):
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            native_text_chars = len("".join(raw_text.split()))
            drawings = page.get_drawings()
            vector_drawing_count = sum(max(1, len(d.get("items", []))) for d in drawings)
            embedded_image_area_ratio = _compute_image_area_ratio(page)
            text_column_count = _estimate_text_columns(page)
            orientation_angle, gray_thumb = _detect_orientation_angle(page, native_text_chars)
            has_table_signals = _detect_has_table_signals(
                page,
                drawings=drawings,
                native_text_chars=native_text_chars,
                embedded_image_area_ratio=embedded_image_area_ratio,
                gray_thumb=gray_thumb,
            )

            mixed_native_image = (
                native_text_chars >= self.settings.native_text_min_chars
                and embedded_image_area_ratio > self.settings.mixed_image_area_ratio
            )
            page_type = self._classify_page_type(
                native_text_chars=native_text_chars,
                vector_drawing_count=vector_drawing_count,
                embedded_image_area_ratio=embedded_image_area_ratio,
                mixed_native_image=mixed_native_image,
            )
            canonical_objects = _extract_canonical_objects(
                page,
                page_num=idx + 1,
                page_type=page_type,
                drawings=drawings,
                native_text_chars=native_text_chars,
                embedded_image_area_ratio=embedded_image_area_ratio,
                has_table_signals=has_table_signals,
                gray_thumb=gray_thumb,
            )

            profiles.append(
                PageProfile(
                    physical_page_num=idx + 1,
                    page_type=page_type,
                    native_text_chars=native_text_chars,
                    vector_drawing_count=vector_drawing_count,
                    embedded_image_area_ratio=embedded_image_area_ratio,
                    text_column_count=text_column_count,
                    orientation_angle=orientation_angle,
                    mixed_native_image=mixed_native_image,
                    has_table_signals=has_table_signals,
                    canonical_objects=canonical_objects,
                    status="pending",
                )
            )
        return profiles

    def _classify_page_type(
        self,
        *,
        native_text_chars: int,
        vector_drawing_count: int,
        embedded_image_area_ratio: float,
        mixed_native_image: bool,
    ) -> PageType:
        if mixed_native_image:
            return "hybrid"
        if native_text_chars >= self.settings.native_text_min_chars:
            return "digital"
        if (
            vector_drawing_count >= self.settings.vector_outline_min_drawings
            and embedded_image_area_ratio <= self.settings.mixed_image_area_ratio
        ):
            return "vector_outlined"
        if embedded_image_area_ratio > 0.05:
            return "scanned"
        if vector_drawing_count >= 10:
            return "vector_outlined"
        return "scanned"


def precommit_page_manifest(
    conn: psycopg.Connection,
    source_id: UUID,
    profiles: list[PageProfile],
) -> None:
    """Pre-commit all 1..N rows into page_manifest and update sources.physical_page_count."""
    conn.execute(
        """
        UPDATE sources
        SET physical_page_count = %s
        WHERE source_id = %s
        """,
        (len(profiles), str(source_id)),
    )
    for profile in profiles:
        conn.execute(
            """
            INSERT INTO page_manifest (
                source_id, physical_page_num, page_type,
                native_text_chars, vector_drawing_count,
                embedded_image_area_ratio, text_column_count,
                orientation_angle, mixed_native_image, has_table_signals,
                canonical_objects_json,
                selected_tool, escalated_to_vlm, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NULL, FALSE, %s)
            ON CONFLICT (source_id, physical_page_num) DO UPDATE SET
                page_type = EXCLUDED.page_type,
                native_text_chars = EXCLUDED.native_text_chars,
                vector_drawing_count = EXCLUDED.vector_drawing_count,
                embedded_image_area_ratio = EXCLUDED.embedded_image_area_ratio,
                text_column_count = EXCLUDED.text_column_count,
                orientation_angle = EXCLUDED.orientation_angle,
                mixed_native_image = EXCLUDED.mixed_native_image,
                has_table_signals = EXCLUDED.has_table_signals,
                canonical_objects_json = EXCLUDED.canonical_objects_json,
                status = EXCLUDED.status
            """,
            (
                str(source_id),
                profile.physical_page_num,
                profile.page_type,
                profile.native_text_chars,
                profile.vector_drawing_count,
                profile.embedded_image_area_ratio,
                profile.text_column_count,
                profile.orientation_angle,
                profile.mixed_native_image,
                profile.has_table_signals,
                json.dumps([r.model_dump() for r in profile.canonical_objects]),
                profile.status,
            ),
        )
