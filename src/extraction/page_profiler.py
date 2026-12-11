"""R03: PyMuPDF physical page profiler, orientation detector, and page_manifest pre-commit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal
from uuid import UUID

import pymupdf
import numpy as np
import psycopg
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


def _detect_orientation_angle(
    page: pymupdf.Page,
    native_text_chars: int,
) -> Literal[0, 90, 180, 270]:
    """Detect page orientation (0, 90, 180, 270) via metadata, text direction, and thumbnail projection."""
    meta_rot = int(page.rotation or 0) % 360
    if meta_rot in (90, 180, 270):
        return meta_rot  # type: ignore[return-value]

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
            return best_angle

    # Render low-DPI grayscale thumbnail to detect sideways scanned pages (90 vs 0)
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
    if pix.width > 0 and pix.height > 0:
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        ink = (arr < 220).astype(np.float32)
        if float(ink.mean()) > 0.003:
            row_profile = ink.mean(axis=1)
            col_profile = ink.mean(axis=0)
            row_var = float(np.var(row_profile))
            col_var = float(np.var(col_profile))
            if col_var > max(row_var * 1.65, 1e-6):
                return 90
    return 0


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
            orientation_angle = _detect_orientation_angle(page, native_text_chars)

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
                orientation_angle, mixed_native_image,
                selected_tool, escalated_to_vlm, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, FALSE, %s)
            ON CONFLICT (source_id, physical_page_num) DO UPDATE SET
                page_type = EXCLUDED.page_type,
                native_text_chars = EXCLUDED.native_text_chars,
                vector_drawing_count = EXCLUDED.vector_drawing_count,
                embedded_image_area_ratio = EXCLUDED.embedded_image_area_ratio,
                text_column_count = EXCLUDED.text_column_count,
                orientation_angle = EXCLUDED.orientation_angle,
                mixed_native_image = EXCLUDED.mixed_native_image,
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
                profile.status,
            ),
        )
