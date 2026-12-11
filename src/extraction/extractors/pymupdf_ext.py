"""Stage 2 primary extractor for upright clean native PDF pages via PyMuPDF."""

from __future__ import annotations

import re
from typing import Any

import pymupdf

from src.extraction.extractors.base import (
    BBox,
    ExtractedTable,
    ExtractedUnit,
    PageExtractionResult,
    compute_config_fingerprint,
    detect_table_unit,
    table_to_markdown,
)
from src.telemetry import StageTimer, TelemetryLogger

EXTRACTOR_NAME = "pymupdf"
EXTRACTOR_VERSION = f"pymupdf-{pymupdf.__version__}"

_FOOTNOTE_RE = re.compile(r"^(?:\*+|\[\d+\]|\d+[.)]\s+|note:|source:)", re.IGNORECASE)


def _point_in_bbox(px: float, py: float, bbox: BBox) -> bool:
    return bbox.x0 <= px <= bbox.x1 and bbox.y0 <= py <= bbox.y1


class PyMuPDFExtractor:
    """Extracts structured headings, prose, footnotes, and native tables using PyMuPDF."""

    def __init__(self, telemetry: TelemetryLogger | None = None) -> None:
        self.telemetry = telemetry

    def cache_fingerprint(self) -> str:
        """Return deterministic configuration/library fingerprint for PyMuPDF caching."""
        return compute_config_fingerprint(
            {
                "extractor": EXTRACTOR_NAME,
                "extractor_version": EXTRACTOR_VERSION,
                "pymupdf_version": pymupdf.__version__,
            }
        )

    def extract_page(
        self,
        page: pymupdf.Page,
        *,
        physical_page_num: int,
        source_id: Any = None,
    ) -> PageExtractionResult:
        """Extract native text blocks and native tables from an upright PDF page."""
        timer = StageTimer()
        with timer:
            page_w = float(page.rect.width)
            page_h = float(page.rect.height)

            # 1. Native table detection
            tables: list[ExtractedTable] = []
            table_bboxes: list[BBox] = []
            try:
                finder = page.find_tables()
                raw_tables = list(finder.tables) if finder else []
            except Exception:
                raw_tables = []

            for tbl in raw_tables:
                raw_rows = tbl.extract() or []
                cleaned_rows = [
                    [str(cell or "").strip() for cell in row]
                    for row in raw_rows
                    if any(str(cell or "").strip() for cell in row)
                ]
                if not cleaned_rows:
                    continue
                headers = cleaned_rows[0]
                data_rows = cleaned_rows[1:]
                col_count = max(len(headers), *(len(r) for r in data_rows)) if data_rows else len(headers)
                if col_count == 0:
                    continue
                norm_headers = [headers[i] if i < len(headers) else f"col_{i + 1}" for i in range(col_count)]
                norm_rows = [
                    [r[i] if i < len(r) else "" for i in range(col_count)]
                    for r in data_rows
                ]
                tx0, ty0, tx1, ty1 = [float(v) for v in tbl.bbox]
                tbbox = BBox(
                    x0=tx0,
                    y0=ty0,
                    x1=tx1,
                    y1=ty1,
                    coord_space="pdf_points",
                    width=page_w,
                    height=page_h,
                )
                table_bboxes.append(tbbox)
                tables.append(
                    ExtractedTable(
                        table_title=None,
                        flattened_headers=norm_headers,
                        rows_json=norm_rows,
                        markdown_text=table_to_markdown(norm_headers, norm_rows),
                        detected_unit=detect_table_unit(*norm_headers),
                        row_count=len(norm_rows),
                        col_count=col_count,
                        integrity_status="valid",
                        bbox_json=tbbox,
                        confidence=0.98,
                        extractor=EXTRACTOR_NAME,
                    )
                )

            # 2. Text block extraction with heading hierarchy & footnote detection
            text_dict = page.get_text("dict")
            raw_blocks: list[tuple[float, float, float, float, str, float, bool]] = []
            font_sizes: list[float] = []

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bx0, by0, bx1, by1 = [float(v) for v in block.get("bbox", (0, 0, 0, 0))]
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                if any(_point_in_bbox(cx, cy, tb) for tb in table_bboxes):
                    continue

                lines_txt: list[str] = []
                max_size = 0.0
                bold_chars = 0
                total_chars = 0
                for line in block.get("lines", []):
                    span_parts: list[str] = []
                    for span in line.get("spans", []):
                        stext = str(span.get("text", ""))
                        if stext.strip():
                            ssize = float(span.get("size", 10.0))
                            max_size = max(max_size, ssize)
                            font_sizes.append(ssize)
                            chars = len(stext.strip())
                            total_chars += chars
                            if (int(span.get("flags", 0)) & 16) or "bold" in str(span.get("font", "")).lower():
                                bold_chars += chars
                        span_parts.append(stext)
                    line_str = "".join(span_parts).strip()
                    if line_str:
                        lines_txt.append(line_str)

                block_text = "\n".join(lines_txt).strip()
                if not block_text:
                    continue
                is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
                raw_blocks.append((bx0, by0, bx1, by1, block_text, max_size, is_bold))

            raw_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
            median_font = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 11.0

            units: list[ExtractedUnit] = []
            heading_stack: list[str] = []

            for bx0, by0, bx1, by1, block_text, max_size, is_bold in raw_blocks:
                unit_type = "text"
                if (
                    len(block_text) <= 120
                    and "\n" not in block_text
                    and (max_size >= median_font * 1.18 or (is_bold and max_size >= median_font * 0.98))
                ):
                    unit_type = "heading"
                    heading_stack = [block_text]
                elif by0 >= page_h * 0.76 and _FOOTNOTE_RE.match(block_text):
                    unit_type = "footnote"

                units.append(
                    ExtractedUnit(
                        unit_type=unit_type,  # type: ignore[arg-type]
                        heading_path=" > ".join(heading_stack) if heading_stack else None,
                        content_text=block_text,
                        bbox_json=BBox(
                            x0=bx0,
                            y0=by0,
                            x1=bx1,
                            y1=by1,
                            coord_space="pdf_points",
                            width=page_w,
                            height=page_h,
                        ),
                        confidence=0.98,
                        extractor=EXTRACTOR_NAME,
                    )
                )

            # 3. Flag large non-trivial embedded images as figure regions (triggers hybrid OCR / VLM check)
            has_figure = False
            page_area = max(1.0, page_w * page_h)
            for info in page.get_image_info(xrefs=True):
                bbox = info.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                r = pymupdf.Rect(bbox) & page.rect
                if not r.is_empty and (r.get_area() / page_area) > 0.04:
                    has_figure = True
                    units.append(
                        ExtractedUnit(
                            unit_type="figure",
                            heading_path=" > ".join(heading_stack) if heading_stack else None,
                            content_text="[Embedded image region]",
                            bbox_json=BBox(
                                x0=float(r.x0),
                                y0=float(r.y0),
                                x1=float(r.x1),
                                y1=float(r.y1),
                                coord_space="pdf_points",
                                width=page_w,
                                height=page_h,
                            ),
                            confidence=0.70,
                            extractor=EXTRACTOR_NAME,
                        )
                    )

        if self.telemetry is not None:
            self.telemetry.log_call(
                stage="extract_pymupdf",
                provider="pymupdf",
                model=EXTRACTOR_VERSION,
                source_id=source_id,
                call_count=1,
                latency_ms=timer.latency_ms,
            )

        confs = [u.confidence for u in units] + [t.confidence for t in tables]
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
            units=units,
            tables=tables,
            mean_confidence=round(mean_conf, 4),
            has_figure_or_chart=has_figure,
        )
