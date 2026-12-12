"""Stage 2 local CPU fallback extractor using RapidOCR + OpenCV grid table reconstruction (and optional Docling)."""

from __future__ import annotations

import importlib.metadata
import io
import re
from functools import lru_cache
from typing import Any, Literal

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.config import Settings, get_settings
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

EXTRACTOR_NAME = "docling"
EXTRACTOR_VERSION = "docling-rapidocr-cv2-v1"

DoclingMode = Literal["docling_fast", "docling_table"]
MODE_FAST: DoclingMode = "docling_fast"
MODE_TABLE: DoclingMode = "docling_table"
_MODE_VERSIONS: dict[DoclingMode, str] = {
    "docling_fast": "docling-fast-rapidocr-v1",
    "docling_table": "docling-table-rapidocr-cv2-v1",
}

_FOOTNOTE_RE = re.compile(r"^(?:\*+|\[\d+\]|\d+[.)]\s+|note:|source:)", re.IGNORECASE)


@lru_cache(maxsize=1)
def _get_rapidocr() -> RapidOCR:
    return RapidOCR()


def _create_docling_converter(*, do_table_structure: bool) -> Any:
    """Create a Docling DocumentConverter using RapidOCR with configurable TableFormer."""
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
    except ImportError:
        return None

    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=do_table_structure,
        ocr_options=RapidOcrOptions(),
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
        }
    )


@lru_cache(maxsize=1)
def get_docling_fast_converter() -> Any:
    """Cached singleton Docling DocumentConverter for prose pages (do_table_structure=False)."""
    return _create_docling_converter(do_table_structure=False)


@lru_cache(maxsize=1)
def get_docling_table_converter() -> Any:
    """Cached singleton Docling DocumentConverter for table pages (do_table_structure=True)."""
    return _create_docling_converter(do_table_structure=True)


def _cluster_positions(coords: list[int], gap: int = 12) -> list[int]:
    if not coords:
        return []
    coords_sorted = sorted(coords)
    clusters: list[list[int]] = [[coords_sorted[0]]]
    for c in coords_sorted[1:]:
        if c - clusters[-1][-1] <= gap:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    return [int(round(sum(cl) / len(cl))) for cl in clusters]


class DoclingLocalExtractor:
    """Local CPU layout & table OCR extractor (RapidOCR + OpenCV Table Grid + optional Docling)."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry

    def cache_fingerprint(self, mode: DoclingMode = MODE_FAST) -> str:
        """Return deterministic configuration/library fingerprint distinguishing fast vs table modes."""
        try:
            rapidocr_ver = importlib.metadata.version("rapidocr-onnxruntime")
        except importlib.metadata.PackageNotFoundError:
            rapidocr_ver = "unknown"
        try:
            docling_ver = importlib.metadata.version("docling")
        except importlib.metadata.PackageNotFoundError:
            docling_ver = "none"
        return compute_config_fingerprint(
            {
                "extractor": mode,
                "extractor_version": _MODE_VERSIONS[mode],
                "do_table_structure": mode == MODE_TABLE,
                "use_docling_pipeline": self.settings.use_docling_pipeline,
                "cv2_version": cv2.__version__,
                "numpy_version": np.__version__,
                "rapidocr_version": rapidocr_ver,
                "docling_version": docling_ver,
            }
        )

    def extract_page_png(
        self,
        png_bytes: bytes,
        *,
        physical_page_num: int,
        source_id: Any = None,
        mode: DoclingMode = MODE_FAST,
    ) -> PageExtractionResult:
        """Run local CPU OCR (+ table reconstruction when mode=='docling_table') and figure checks."""
        ext_version = _MODE_VERSIONS[mode]
        timer = StageTimer()
        with timer:
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return PageExtractionResult(
                    physical_page_num=physical_page_num,
                    extractor=mode,
                    extractor_version=ext_version,
                    mean_confidence=0.0,
                )

            img_h, img_w = img.shape[:2]

            # Optional full Docling DocumentConverter singleton path when enabled & installed
            if self.settings.use_docling_pipeline:
                docling_res = self._try_docling_converter(
                    png_bytes=png_bytes,
                    physical_page_num=physical_page_num,
                    mode=mode,
                    ext_version=ext_version,
                    img_w=img_w,
                    img_h=img_h,
                )
                if docling_res is not None:
                    if self.telemetry is not None:
                        self.telemetry.log_call(
                            stage=f"extract_{mode}",
                            provider="local",
                            model=ext_version,
                            source_id=source_id,
                            call_count=1,
                            latency_ms=timer.latency_ms,
                        )
                    return docling_res

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 1. RapidOCR word/line recognition (with 180-deg fallback if upside down)
            ocr = _get_rapidocr()
            ocr_items = self._run_rapidocr(ocr, img)
            mean_ocr_conf = (
                sum(it[5] for it in ocr_items) / len(ocr_items) if ocr_items else 0.0
            )
            if (not ocr_items or mean_ocr_conf < 0.72) and float((gray < 220).mean()) > 0.01:
                flipped = cv2.rotate(img, cv2.ROTATE_180)
                flipped_items = self._run_rapidocr(ocr, flipped)
                flipped_score = sum(len(it[4]) * it[5] for it in flipped_items)
                orig_score = sum(len(it[4]) * it[5] for it in ocr_items)
                if flipped_score > orig_score * 1.15:
                    img = flipped
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    ocr_items = flipped_items

            # 2. Only extract table grids in docling_table mode (skip on fast prose pages)
            if mode == MODE_TABLE:
                tables, table_boxes = self._extract_grid_tables(
                    gray, ocr_items, img_w, img_h, extractor_name=mode
                )
            else:
                tables, table_boxes = [], []

            # 3. Remaining non-table OCR items -> headings, prose, footnotes
            non_table_items = [
                item
                for item in ocr_items
                if not any(
                    tb.x0 <= (item[0] + item[2]) / 2 <= tb.x1
                    and tb.y0 <= (item[1] + item[3]) / 2 <= tb.y1
                    for tb in table_boxes
                )
            ]
            non_table_items.sort(key=lambda it: (round(it[1] / 12.0), it[0]))

            heights = sorted(max(1.0, it[3] - it[1]) for it in non_table_items)
            median_h = heights[len(heights) // 2] if heights else 24.0

            units: list[ExtractedUnit] = []
            heading_stack: list[str] = []
            for x0, y0, x1, y1, text, conf in non_table_items:
                box_h = y1 - y0
                unit_type = "text"
                if len(text) <= 100 and (box_h >= median_h * 1.32 or (text.isupper() and len(text) >= 4)):
                    unit_type = "heading"
                    heading_stack = [text]
                elif y0 >= img_h * 0.78 and _FOOTNOTE_RE.match(text):
                    unit_type = "footnote"
                units.append(
                    ExtractedUnit(
                        unit_type=unit_type,  # type: ignore[arg-type]
                        heading_path=" > ".join(heading_stack) if heading_stack else None,
                        content_text=text,
                        bbox_json=BBox(
                            x0=x0,
                            y0=y0,
                            x1=x1,
                            y1=y1,
                            coord_space="image_px",
                            width=float(img_w),
                            height=float(img_h),
                        ),
                        confidence=round(min(1.0, max(0.0, conf)), 4),
                        extractor=mode,
                    )
                )

            # 4. Detect large uncovered graphic/chart regions (triggers Stage 3 escalation)
            chart_units = self._detect_graphic_regions(
                gray=gray,
                ocr_items=ocr_items,
                table_boxes=table_boxes,
                img_w=img_w,
                img_h=img_h,
                heading_path=" > ".join(heading_stack) if heading_stack else None,
                extractor_name=mode,
            )
            has_figure_or_chart = len(chart_units) > 0
            units.extend(chart_units)

        confs = [it[5] for it in ocr_items]
        mean_conf = sum(confs) / len(confs) if confs else (0.40 if has_figure_or_chart else 0.0)
        if has_figure_or_chart:
            mean_conf = min(mean_conf, 0.75)

        if self.telemetry is not None:
            self.telemetry.log_call(
                stage=f"extract_{mode}",
                provider="local",
                model=ext_version,
                source_id=source_id,
                call_count=1,
                latency_ms=timer.latency_ms,
            )

        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=mode,
            extractor_version=ext_version,
            units=units,
            tables=tables,
            mean_confidence=round(mean_conf, 4),
            has_figure_or_chart=has_figure_or_chart,
        )

    @staticmethod
    def _try_docling_converter(
        *,
        png_bytes: bytes,
        physical_page_num: int,
        mode: DoclingMode,
        ext_version: str,
        img_w: int,
        img_h: int,
    ) -> PageExtractionResult | None:
        converter = (
            get_docling_table_converter()
            if mode == MODE_TABLE
            else get_docling_fast_converter()
        )
        if converter is None:
            return None
        try:
            from docling.datamodel.base_models import DocumentStream
        except ImportError:
            return None

        stream = DocumentStream(name=f"page_{physical_page_num}.png", stream=io.BytesIO(png_bytes))
        conv_res = converter.convert(stream)
        dl_doc = conv_res.document

        units: list[ExtractedUnit] = []
        for item in getattr(dl_doc, "texts", []) or []:
            txt = str(getattr(item, "text", "") or "").strip()
            if not txt:
                continue
            label = str(getattr(item, "label", "") or "").lower()
            unit_type = "heading" if "header" in label or "title" in label else "text"
            if "footnote" in label:
                unit_type = "footnote"
            bbox_obj = None
            prov_list = getattr(item, "prov", None) or []
            if prov_list and getattr(prov_list[0], "bbox", None) is not None:
                b = prov_list[0].bbox
                l, r = float(b.l), float(b.r)
                t, bot = float(b.t), float(b.b)
                bbox_obj = BBox(
                    x0=min(l, r),
                    y0=min(t, bot),
                    x1=max(l, r),
                    y1=max(t, bot),
                    coord_space="image_px",
                    width=float(img_w),
                    height=float(img_h),
                )
            units.append(
                ExtractedUnit(
                    unit_type=unit_type,  # type: ignore[arg-type]
                    content_text=txt,
                    bbox_json=bbox_obj,
                    confidence=0.90,
                    extractor=mode,
                )
            )

        tables: list[ExtractedTable] = []
        if mode == MODE_TABLE:
            for tbl in getattr(dl_doc, "tables", []) or []:
                df = tbl.export_to_dataframe()
                headers = [str(c) for c in list(df.columns)]
                rows = [[str(v) for v in row] for row in df.values.tolist()]
                tables.append(
                    ExtractedTable(
                        flattened_headers=headers,
                        rows_json=rows,
                        markdown_text=table_to_markdown(headers, rows),
                        detected_unit=detect_table_unit(*headers),
                        row_count=len(rows),
                        col_count=len(headers),
                        integrity_status="valid",
                        confidence=0.90,
                        extractor=mode,
                    )
                )

        if not units and not tables:
            return None
        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=mode,
            extractor_version=ext_version,
            units=units,
            tables=tables,
            mean_confidence=0.90,
            has_figure_or_chart=False,
        )

    @staticmethod
    def _run_rapidocr(
        ocr: RapidOCR,
        img: np.ndarray,
    ) -> list[tuple[float, float, float, float, str, float]]:
        ocr_raw, _ = ocr(img)
        items: list[tuple[float, float, float, float, str, float]] = []
        if ocr_raw:
            for entry in ocr_raw:
                box, text, conf = entry[0], str(entry[1] or "").strip(), float(entry[2])
                if not text:
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                items.append((min(xs), min(ys), max(xs), max(ys), text, conf))
        return items

    @staticmethod
    def _extract_grid_tables(
        gray: np.ndarray,
        ocr_items: list[tuple[float, float, float, float, str, float]],
        img_w: int,
        img_h: int,
        *,
        extractor_name: str = MODE_TABLE,
    ) -> tuple[list[ExtractedTable], list[BBox]]:
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        h_len = max(25, img_w // 20)
        v_len = max(25, img_h // 25)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        grid_mask = cv2.add(h_lines, v_lines)
        grid_mask = cv2.dilate(grid_mask, np.ones((5, 5), np.uint8), iterations=1)

        contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tables: list[ExtractedTable] = []
        table_boxes: list[BBox] = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < img_w * 0.15 or h < 60:
                continue
            roi_h = h_lines[y : y + h, x : x + w]
            roi_v = v_lines[y : y + h, x : x + w]
            ys_proj = np.where(roi_h.mean(axis=1) > 40)[0]
            xs_proj = np.where(roi_v.mean(axis=0) > 40)[0]
            row_bounds = _cluster_positions((ys_proj + y).tolist(), gap=15)
            col_bounds = _cluster_positions((xs_proj + x).tolist(), gap=15)

            if len(row_bounds) < 2 or len(col_bounds) < 2:
                continue

            table_ocr = [
                it
                for it in ocr_items
                if x <= (it[0] + it[2]) / 2 <= x + w and y <= (it[1] + it[3]) / 2 <= y + h
            ]
            if not table_ocr:
                continue

            n_rows = len(row_bounds) - 1
            n_cols = len(col_bounds) - 1
            grid_cells: list[list[list[str]]] = [[[] for _ in range(n_cols)] for _ in range(n_rows)]
            cell_confs: list[float] = []

            for ix0, iy0, ix1, iy1, text, conf in table_ocr:
                cx, cy = (ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0
                r_idx = next(
                    (r for r in range(n_rows) if row_bounds[r] - 5 <= cy <= row_bounds[r + 1] + 5),
                    None,
                )
                c_idx = next(
                    (c for c in range(n_cols) if col_bounds[c] - 5 <= cx <= col_bounds[c + 1] + 5),
                    None,
                )
                if r_idx is not None and c_idx is not None:
                    grid_cells[r_idx][c_idx].append(text)
                    cell_confs.append(conf)

            rendered_rows = [
                [" ".join(grid_cells[r][c]).strip() for c in range(n_cols)]
                for r in range(n_rows)
            ]
            non_empty_rows = [r for r in rendered_rows if any(cell for cell in r)]
            if len(non_empty_rows) < 2:
                continue

            headers = non_empty_rows[0]
            data_rows = non_empty_rows[1:]
            tbbox = BBox(
                x0=float(x),
                y0=float(y),
                x1=float(x + w),
                y1=float(y + h),
                coord_space="image_px",
                width=float(img_w),
                height=float(img_h),
            )
            table_boxes.append(tbbox)
            mean_c = sum(cell_confs) / len(cell_confs) if cell_confs else 0.85
            tables.append(
                ExtractedTable(
                    flattened_headers=headers,
                    rows_json=data_rows,
                    markdown_text=table_to_markdown(headers, data_rows),
                    detected_unit=detect_table_unit(*headers),
                    row_count=len(data_rows),
                    col_count=n_cols,
                    integrity_status="valid",
                    bbox_json=tbbox,
                    confidence=round(mean_c, 4),
                    extractor=extractor_name,
                )
            )
        return tables, table_boxes

    @staticmethod
    def _detect_graphic_regions(
        *,
        gray: np.ndarray,
        ocr_items: list[tuple[float, float, float, float, str, float]],
        table_boxes: list[BBox],
        img_w: int,
        img_h: int,
        heading_path: str | None,
        extractor_name: str = MODE_FAST,
    ) -> list[ExtractedUnit]:
        """Identify large non-text graphic/chart contours left uncovered by OCR and tables."""
        ink = (gray < 220).astype(np.uint8) * 255
        for ix0, iy0, ix1, iy1, _, _ in ocr_items:
            px0 = max(0, int(ix0) - 6)
            py0 = max(0, int(iy0) - 6)
            px1 = min(img_w, int(ix1) + 6)
            py1 = min(img_h, int(iy1) + 6)
            ink[py0:py1, px0:px1] = 0
        for tb in table_boxes:
            px0, py0, px1, py1 = tb.to_image_px(img_w, img_h)
            ink[max(0, py0 - 6) : min(img_h, py1 + 6), max(0, px0 - 6) : min(img_w, px1 + 6)] = 0

        # Group dense non-text graphic pixels into chart/figure regions
        dilated = cv2.dilate(ink, np.ones((15, 15), np.uint8), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        page_area = float(img_w * img_h)
        charts: list[ExtractedUnit] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if (w * h) / max(1.0, page_area) < 0.025:
                continue
            roi_ink = ink[y : y + h, x : x + w]
            ink_density = float(roi_ink.mean() / 255.0)
            ink_page_fraction = float((roi_ink > 0).sum()) / max(1.0, page_area)
            # Ignore thin hollow box outlines around already-OCR'd text; require substantial graphic ink.
            if ink_density < 0.04 or ink_page_fraction < 0.008:
                continue
            charts.append(
                ExtractedUnit(
                    unit_type="chart",
                    heading_path=heading_path,
                    content_text="[Uncovered graphic or chart region requiring VLM extraction]",
                    bbox_json=BBox(
                        x0=float(x),
                        y0=float(y),
                        x1=float(x + w),
                        y1=float(y + h),
                        coord_space="image_px",
                        width=float(img_w),
                        height=float(img_h),
                    ),
                    confidence=0.55,
                    extractor=extractor_name,
                )
            )
        return charts
