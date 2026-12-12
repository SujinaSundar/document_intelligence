"""R03: PyMuPDF physical page profiler, orientation detector, and page_manifest pre-commit."""

from __future__ import annotations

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


class PageProfile(BaseModel):
    """Measured physical signals for a single PDF page (1-indexed)."""

    physical_page_num: int = Field(ge=1)
    page_type: PageType
    native_text_chars: int = Field(ge=0)
    vector_drawing_count: int = Field(ge=0)
    embedded_image_area_ratio: float = Field(ge=0.0, le=1.0)
    text_column_count: int = Field(ge=0)
    orientation_angle: Literal[0, 90, 180, 270] = 0
    mixed_native_image: bool = False
    has_table_signals: bool = False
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
                selected_tool, escalated_to_vlm, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, FALSE, %s)
            ON CONFLICT (source_id, physical_page_num) DO UPDATE SET
                page_type = EXCLUDED.page_type,
                native_text_chars = EXCLUDED.native_text_chars,
                vector_drawing_count = EXCLUDED.vector_drawing_count,
                embedded_image_area_ratio = EXCLUDED.embedded_image_area_ratio,
                text_column_count = EXCLUDED.text_column_count,
                orientation_angle = EXCLUDED.orientation_angle,
                mixed_native_image = EXCLUDED.mixed_native_image,
                has_table_signals = EXCLUDED.has_table_signals,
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
                profile.status,
            ),
        )
