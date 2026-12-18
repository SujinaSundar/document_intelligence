"""Stage 2 local CPU fallback extractor using RapidOCR + OpenCV grid table reconstruction (and optional Docling)."""

from __future__ import annotations

import importlib.metadata
import io
import re
import threading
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
    "docling_fast": "docling-fast-rapidocr-v4",  # v4: OCR at full 300-dpi resolution (word spaces kept)
    "docling_table": "docling-table-rapidocr-cv2-v5",  # v5: raw_metadata.table_text_loss
}
OCR_MAX_SIDE_LEN = 4000  # >= A4 / US letter at 300 dpi (3508 / 3300 px)

_NUMERIC_CELL_TOKEN_RE = re.compile(r"(?:\(\s*\d[\d,]*(?:\.\d+)?\s*\)|-?\d[\d,]*(?:\.\d+)?)")
_SHORT_NUM_DASH_RE = re.compile(r"^(?:[$£€]?\s*(?:\(\s*\d[\d,]*(?:\.\d+)?\s*\)|-?\d[\d,]*(?:\.\d+)?)|[-–—]+)$")

_FOOTNOTE_RE = re.compile(r"^(?:\*+|\[\d+\]|\d+[.)]\s+|note:|source:)", re.IGNORECASE)


_OCR_THREAD_LOCAL = threading.local()
_DOCLING_CONV_LOCK = threading.RLock()


def _get_rapidocr() -> RapidOCR:
    """Return a thread-local RapidOCR instance so bounded OCR worker threads run safely in parallel."""
    ocr = getattr(_OCR_THREAD_LOCAL, "instance", None)
    if ocr is None:
        gpu_cmd = get_settings().gpu_infer_cmd
        if gpu_cmd:
            from src.gpu_remote import make_remote_rapidocr

            ocr = make_remote_rapidocr(gpu_cmd)
        else:
            ocr = RapidOCR()
        # RapidOCR shrinks the page to max_side_len (default 2000 px) before cropping text lines; a 300-dpi page
        # (2550x3300) then loses its narrow word gaps ("workedinclosecoordinationwith"). Keep full resolution.
        ocr.max_side_len = OCR_MAX_SIDE_LEN
        _OCR_THREAD_LOCAL.instance = ocr
    return ocr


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


# share of a table box's OCR text allowed to be missing from its cells before the page goes to vision
_TABLE_TEXT_LOSS_LIMIT = 0.10


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def table_text_loss(tables: list[ExtractedTable], table_boxes: list[BBox], ocr_items: list[Any]) -> float:
    """Worst share (by characters) of a table box's OCR text that is in none of that table's cells. Text inside
    a table box is skipped by the prose step, so text the table reconstruction drops is otherwise lost silently."""
    worst = 0.0
    for table, box in zip(tables, table_boxes, strict=False):
        cells = _alnum(" ".join(table.flattened_headers) + " " + " ".join(" ".join(r) for r in table.rows_json))
        inside = [
            _alnum(str(it[4])) for it in ocr_items
            if box.x0 <= (it[0] + it[2]) / 2 <= box.x1 and box.y0 <= (it[1] + it[3]) / 2 <= box.y1
        ]
        total = sum(len(t) for t in inside)
        if total:
            worst = max(worst, sum(len(t) for t in inside if t and t not in cells) / total)
    return worst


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

            # 2b. Pre-table surgical strip recovery: catch dropped dense lines / garbled tokens
            # before grouping borderless shaded tables or prose units.
            ocr_items = self._recover_missing_ocr_items(
                img=img,
                gray=gray,
                ocr=ocr,
                ocr_items=ocr_items,
                table_boxes=table_boxes,
                img_w=img_w,
                img_h=img_h,
                conf_threshold=self.settings.unit_outlier_confidence_threshold,
            )

            # 2c. For borderless/row-shaded tables (e.g. left label + right detail bands), run on complete OCR items
            unparsed_multicolumn = False
            if mode == MODE_TABLE and not tables:
                b_tables, b_boxes, unparsed_multicolumn = self._extract_borderless_shaded_tables(
                    gray, ocr_items, img_w, img_h, extractor_name=mode
                )
                tables.extend(b_tables)
                table_boxes.extend(b_boxes)

            text_loss = table_text_loss(tables, table_boxes, ocr_items) if tables else 0.0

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
            raw_metadata={
                **({"unparsed_multicolumn_table": True} if unparsed_multicolumn else {}),
                **({"table_text_loss": round(text_loss, 3)} if text_loss >= _TABLE_TEXT_LOSS_LIMIT else {}),
            },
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
        with _DOCLING_CONV_LOCK:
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
    def _is_multicolumn_tabular_layout(
        right_items: list[tuple[float, float, float, float, str, float]],
        img_w: int,
        img_h: int,
    ) -> bool:
        """Detect when right-column items form >= 2 separate data columns (i.e. >= 3 cols total)."""
        if not right_items:
            return False

        row_tol = max(10.0, img_h * 0.004)
        gap_tol = max(8.0, img_w * 0.004)
        rows: dict[int, list[tuple[float, float, float, float, str, float]]] = {}
        short_numeric_items = 0

        for it in right_items:
            cy = (it[1] + it[3]) * 0.5
            rows.setdefault(round(cy / row_tol), []).append(it)
            txt = it[4].strip()
            if len(txt) <= 20 and _SHORT_NUM_DASH_RE.match(txt):
                short_numeric_items += 1

        multi_box_rows = 0
        numeric_token_rows = 0
        for r_items in rows.values():
            r_sorted = sorted(r_items, key=lambda x: x[0])
            distinct_cols = 1
            for prev_it, cur_it in zip(r_sorted, r_sorted[1:]):
                if cur_it[0] - prev_it[2] >= gap_tol:
                    distinct_cols += 1
            if distinct_cols >= 2:
                multi_box_rows += 1
            row_txt = " ".join(it[4] for it in r_sorted)
            num_tokens = _NUMERIC_CELL_TOKEN_RE.findall(row_txt)
            alpha_words = re.findall(r"[A-Za-z]{3,}", row_txt)
            if len(num_tokens) >= 3 and len(alpha_words) <= 5:
                numeric_token_rows += 1

        return multi_box_rows >= 2 or numeric_token_rows >= 3 or short_numeric_items >= 6

    @classmethod
    def _extract_borderless_shaded_tables(
        cls,
        gray: np.ndarray,
        ocr_items: list[tuple[float, float, float, float, str, float]],
        img_w: int,
        img_h: int,
        *,
        extractor_name: str = MODE_TABLE,
    ) -> tuple[list[ExtractedTable], list[BBox], bool]:
        """Reconstruct 2-column label/detail prose tables; refuse to collapse >=3-col numeric tables."""
        if len(ocr_items) < 4 or img_w < 200 or img_h < 200:
            return [], [], False

        # Detect wide horizontal ruling lines (e.g. divider lines between sections/rows)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        h_len = max(40, int(img_w * 0.25))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
        ys_proj = np.where(h_lines.mean(axis=1) > 35)[0]
        h_bounds = _cluster_positions(ys_proj.tolist(), gap=15)

        # Also detect light-shaded rectangular regions (e.g. shaded sidebar/row bands)
        shaded_mask = ((gray >= 215) & (gray <= 246)).astype(np.uint8)
        row_shade = shaded_mask.mean(axis=1)
        shaded_rows = np.where(row_shade >= 0.14)[0]
        if len(h_bounds) < 2 and len(shaded_rows) < max(20, int(img_h * 0.05)):
            return [], [], False

        # Look for a clear left-label column (x1 <= 36% width) + wide right-body column (x0 >= gutter)
        left_items = [it for it in ocr_items if it[0] <= img_w * 0.26 and it[2] <= img_w * 0.36 and it[1] > img_h * 0.08 and it[3] < img_h * 0.92]
        if len(left_items) < 2:
            return [], [], False

        left_max_x1 = max(it[2] for it in left_items)
        gutter_x = left_max_x1 + max(12.0, img_w * 0.008)
        right_items = [it for it in ocr_items if it[0] >= gutter_x and it[1] > img_h * 0.08 and it[3] < img_h * 0.92]
        if len(right_items) < 2:
            return [], [], False

        # Guard: if right_items actually represent a >= 3-column numeric/data grid (e.g. financial statement table),
        # refuse to collapse columns into 2-col "Item | Details" and signal escalation instead.
        band_y0_all = min(it[1] for it in left_items) - 12.0
        band_y1_all = max(it[3] for it in left_items) + max(40.0, img_h * 0.04)
        table_right_items = [it for it in right_items if band_y0_all <= (it[1] + it[3]) * 0.5 <= band_y1_all]
        if cls._is_multicolumn_tabular_layout(table_right_items, img_w, img_h):
            return [], [], True

        # Group left_items into distinct label blocks by vertical gap (> 38px at 300dpi or proportional)
        left_sorted = sorted(left_items, key=lambda it: it[1])
        label_groups: list[list[tuple[float, float, float, float, str, float]]] = [[left_sorted[0]]]
        v_gap_tol = max(18.0, img_h * 0.011)
        for it in left_sorted[1:]:
            prev_y1 = label_groups[-1][-1][3]
            if it[1] - prev_y1 <= v_gap_tol:
                label_groups[-1].append(it)
            else:
                label_groups.append([it])

        if len(label_groups) < 2:
            return [], [], False

        # Verify right-column lines align horizontally beside those label groups
        rows_out: list[list[str]] = []
        used_items: list[tuple[float, float, float, float, str, float]] = []
        table_top_y = min(lg[0][1] for lg in label_groups) - 10.0
        bottom_limit_y = max(it[3] for it in right_items) + 10.0
        for b_y in h_bounds:
            if b_y > table_top_y + 20.0:
                # Prefer closing at a horizontal rule below the last label group if one exists
                if b_y > label_groups[-1][-1][3]:
                    bottom_limit_y = min(bottom_limit_y, float(b_y))
                    break

        for g_idx, lg in enumerate(label_groups):
            band_y0 = lg[0][1] - 12.0
            band_y1 = (
                label_groups[g_idx + 1][0][1] - 10.0
                if g_idx + 1 < len(label_groups)
                else bottom_limit_y
            )
            band_right = sorted(
                [it for it in right_items if band_y0 <= (it[1] + it[3]) * 0.5 <= band_y1],
                key=lambda it: (round(it[1] / 12.0), it[0]),
            )
            if not band_right:
                continue
            label_txt = " ".join(it[4] for it in lg).strip()
            detail_txt = " ".join(it[4] for it in band_right).strip()
            if label_txt and detail_txt:
                rows_out.append([label_txt, detail_txt])
                used_items.extend(lg)
                used_items.extend(band_right)

        if len(rows_out) < 2:
            return [], [], False

        tx0 = min(it[0] for it in used_items)
        ty0 = min(it[1] for it in used_items)
        tx1 = max(it[2] for it in used_items)
        ty1 = max(it[3] for it in used_items)
        tbbox = BBox(
            x0=float(tx0),
            y0=float(ty0),
            x1=float(tx1),
            y1=float(ty1),
            coord_space="image_px",
            width=float(img_w),
            height=float(img_h),
        )
        headers = ["Item", "Details"]
        mean_c = sum(it[5] for it in used_items) / len(used_items)
        tbl = ExtractedTable(
            flattened_headers=headers,
            rows_json=rows_out,
            markdown_text=table_to_markdown(headers, rows_out),
            detected_unit=detect_table_unit(headers[0], headers[1], *(r[1] for r in rows_out)),
            row_count=len(rows_out),
            col_count=2,
            integrity_status="valid",
            bbox_json=tbbox,
            confidence=round(mean_c, 4),
            extractor=extractor_name,
        )
        return [tbl], [tbbox], False

    @staticmethod
    def _dedup_int_boxes(raw_boxes: list[list[int]]) -> list[list[int]]:
        dedup_boxes: list[list[int]] = []
        for b in raw_boxes:
            if len(b) != 4:
                continue
            bx0, by0, bx1, by1 = [int(v) for v in b]
            if bx1 <= bx0 or by1 <= by0:
                continue
            overlaps = False
            for kb in dedup_boxes:
                ix0, iy0 = max(bx0, kb[0]), max(by0, kb[1])
                ix1, iy1 = min(bx1, kb[2]), min(by1, kb[3])
                if ix1 > ix0 and iy1 > iy0:
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    min_area = max(1.0, float(min((bx1 - bx0) * (by1 - by0), (kb[2] - kb[0]) * (kb[3] - kb[1]))))
                    if inter / min_area > 0.60:
                        overlaps = True
                        break
            if not overlaps:
                dedup_boxes.append([bx0, by0, bx1, by1])
        return dedup_boxes

    @staticmethod
    def _ocr_single_strip_crop(
        ocr: RapidOCR,
        img: np.ndarray,
        box: list[int],
        img_w: int,
        img_h: int,
    ) -> list[tuple[float, float, float, float, str, float]]:
        """Pad, 2x-upscale, and OCR a single horizontal strip (det+rec with single-line rec_only fallback)."""
        sx0, sy0, sx1, sy1 = box
        box_h = sy1 - sy0
        pad_x = max(20, int(img_w * 0.012))
        pad_y = max(10, int(box_h * 0.25))
        cx0 = max(0, sx0 - pad_x)
        cy0 = max(0, sy0 - pad_y)
        cx1 = min(img_w, sx1 + pad_x)
        cy1 = min(img_h, sy1 + pad_y)
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return []

        scale = 2.0
        up = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        border = 16
        padded = cv2.copyMakeBorder(
            up, border, border, border, border, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )

        strip_items: list[tuple[float, float, float, float, str, float]] = []
        det_res, _ = ocr(padded, use_det=True, use_cls=False, use_rec=True)
        if det_res:
            for entry in det_res:
                poly, text, conf = entry[0], str(entry[1] or "").strip(), float(entry[2])
                if not text:
                    continue
                xs = [max(0.0, (float(pt[0]) - border) / scale) for pt in poly]
                ys = [max(0.0, (float(pt[1]) - border) / scale) for pt in poly]
                strip_items.append(
                    (cx0 + min(xs), cy0 + min(ys), cx0 + max(xs), cy0 + max(ys), text, conf)
                )

        best_alnum = max((sum(ch.isalnum() for ch in it[4]) for it in strip_items), default=0)
        max_conf = max((it[5] for it in strip_items), default=0.0)
        single_line_limit = max(65, int(img_h * 0.028))
        if box_h <= single_line_limit and (not strip_items or best_alnum < 4 or max_conf < 0.78):
            rec_res, _ = ocr(padded, use_det=False, use_cls=False, use_rec=True)
            if rec_res:
                for entry in rec_res:
                    text, conf = str(entry[0] or "").strip(), float(entry[1])
                    rec_alnum = sum(ch.isalnum() for ch in text)
                    if text and (rec_alnum > best_alnum or conf > max_conf):
                        strip_items = [(float(sx0), float(sy0), float(sx1), float(sy1), text, conf)]
                        break
        return strip_items

    @classmethod
    def _recover_missing_ocr_items(
        cls,
        *,
        img: np.ndarray,
        gray: np.ndarray,
        ocr: RapidOCR,
        ocr_items: list[tuple[float, float, float, float, str, float]],
        table_boxes: list[BBox],
        img_w: int,
        img_h: int,
        conf_threshold: float,
    ) -> list[tuple[float, float, float, float, str, float]]:
        """Detect uncovered horizontal text strips or garbled OCR boxes and recover them on cropped lines."""
        from src.extraction.completeness import _NUMERIC_CELL_RE, _find_uncovered_text_strips

        ink_mask = gray < 225
        if img_h > 20 and img_w > 20:
            ink_mask[:4, :] = False
            ink_mask[-4:, :] = False
            ink_mask[:, :4] = False
            ink_mask[:, -4:] = False

        covered_mask = np.zeros_like(ink_mask, dtype=bool)
        outlier_boxes: list[list[int]] = []
        for ix0, iy0, ix1, iy1, txt, conf in ocr_items:
            px0 = max(0, int(round(ix0)) - 4)
            py0 = max(0, int(round(iy0)) - 4)
            px1 = min(img_w, int(round(ix1)) + 4)
            py1 = min(img_h, int(round(iy1)) + 4)
            covered_mask[py0:py1, px0:px1] = True
            stripped = "".join(txt.split())
            if len(stripped) >= 3:
                alnum = sum(ch.isalnum() for ch in stripped)
                is_num = any(ch.isdigit() for ch in stripped) and bool(_NUMERIC_CELL_RE.match(stripped))
                is_garbled = len(stripped) >= 4 and (alnum / max(1, len(stripped))) < 0.35 and not is_num
                if is_garbled or conf < conf_threshold:
                    outlier_boxes.append([int(round(ix0)), int(round(iy0)), int(round(ix1)), int(round(iy1))])

        for tb in table_boxes:
            tx0, ty0, tx1, ty1 = tb.to_image_px(img_w, img_h)
            covered_mask[max(0, ty0 - 6) : min(img_h, ty1 + 6), max(0, tx0 - 6) : min(img_w, tx1 + 6)] = True

        strips = _find_uncovered_text_strips(ink_mask, covered_mask)
        target_boxes = cls._dedup_int_boxes(strips + outlier_boxes)
        if not target_boxes:
            return ocr_items

        updated = list(ocr_items)
        for box in target_boxes:
            for rx0, ry0, rx1, ry1, rtext, rconf in cls._ocr_single_strip_crop(ocr, img, box, img_w, img_h):
                r_alnum = sum(ch.isalnum() for ch in rtext)
                if r_alnum == 0 and len(rtext) < 2:
                    continue
                replaced = False
                duplicate = False
                for idx, (ex0, ey0, ex1, ey1, etext, econf) in enumerate(updated):
                    ix0, iy0 = max(rx0, ex0), max(ry0, ey0)
                    ix1, iy1 = min(rx1, ex1), min(ry1, ey1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    min_a = max(1.0, float(min((ex1 - ex0) * (ey1 - ey0), (rx1 - rx0) * (ry1 - ry0))))
                    if inter / min_a > 0.45:
                        ex_alnum = sum(ch.isalnum() for ch in etext)
                        if (ex_alnum <= 2 and r_alnum >= 4) or (rconf >= econf + 0.08 and r_alnum >= ex_alnum):
                            updated[idx] = (rx0, ry0, rx1, ry1, rtext, rconf)
                            replaced = True
                        else:
                            duplicate = True
                        break
                if not replaced and not duplicate:
                    updated.append((rx0, ry0, rx1, ry1, rtext, rconf))
        return updated

    def recover_uncovered_text_strips(
        self,
        png_bytes: bytes,
        base_result: PageExtractionResult,
        strip_bboxes: list[list[int]],
        outlier_bboxes: list[list[int]] | None = None,
        *,
        source_id: Any = None,
    ) -> PageExtractionResult:
        """Tier 1 surgical recovery: upscale and re-OCR uncovered text strips & low-conf/garbled units."""
        dedup_boxes = self._dedup_int_boxes(list(strip_bboxes or []) + list(outlier_bboxes or []))
        if not dedup_boxes:
            return base_result

        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return base_result
        img_h, img_w = img.shape[:2]

        ocr = _get_rapidocr()
        timer = StageTimer()
        units = list(base_result.units)
        recovered_any = False

        with timer:
            for box in dedup_boxes:
                for rx0, ry0, rx1, ry1, rtext, rconf in self._ocr_single_strip_crop(ocr, img, box, img_w, img_h):
                    r_alnum = sum(ch.isalnum() for ch in rtext)
                    if r_alnum == 0 and len(rtext) < 2:
                        continue
                    new_box = BBox(
                        x0=max(0.0, float(rx0)),
                        y0=max(0.0, float(ry0)),
                        x1=min(float(img_w), float(rx1)),
                        y1=min(float(img_h), float(ry1)),
                        coord_space="image_px",
                        width=float(img_w),
                        height=float(img_h),
                    )

                    # Replace overlapping lower-quality/garbled unit or insert new recovered line
                    replaced = False
                    duplicate = False
                    for idx, existing in enumerate(units):
                        if existing.bbox_json is None:
                            continue
                        ex0, ey0, ex1, ey1 = existing.bbox_json.to_image_px(img_w, img_h)
                        ix0, iy0 = max(int(rx0), ex0), max(int(ry0), ey0)
                        ix1, iy1 = min(int(rx1), ex1), min(int(ry1), ey1)
                        if ix1 <= ix0 or iy1 <= iy0:
                            continue
                        inter = float((ix1 - ix0) * (iy1 - iy0))
                        e_area = max(1.0, float((ex1 - ex0) * (ey1 - ey0)))
                        n_area = max(1.0, float((rx1 - rx0) * (ry1 - ry0)))
                        if inter / min(e_area, n_area) > 0.45:
                            ex_alnum = sum(ch.isalnum() for ch in existing.content_text)
                            if (ex_alnum <= 2 and r_alnum >= 4) or (
                                rconf >= existing.confidence + 0.08 and r_alnum >= ex_alnum
                            ):
                                units[idx] = ExtractedUnit(
                                    unit_type=existing.unit_type,
                                    heading_path=existing.heading_path,
                                    content_text=rtext,
                                    bbox_json=new_box,
                                    confidence=round(min(1.0, max(0.0, rconf)), 4),
                                    extractor="strip_ocr",
                                )
                                replaced = True
                                recovered_any = True
                            else:
                                duplicate = True
                            break

                    if not replaced and not duplicate:
                        units.append(
                            ExtractedUnit(
                                unit_type="text",
                                heading_path=None,
                                content_text=rtext,
                                bbox_json=new_box,
                                confidence=round(min(1.0, max(0.0, rconf)), 4),
                                extractor="strip_ocr",
                            )
                        )
                        recovered_any = True

        if not recovered_any:
            return base_result

        # Re-sort units in reading order and refresh mean confidence
        def _sort_key(u: ExtractedUnit) -> tuple[int, float]:
            if u.bbox_json is None:
                return (999999, 0.0)
            ux0, uy0, _, _ = u.bbox_json.to_image_px(img_w, img_h)
            return (round(uy0 / 12.0), float(ux0))

        units.sort(key=_sort_key)
        confs = [u.confidence for u in units] + [t.confidence for t in base_result.tables]
        mean_c = sum(confs) / len(confs) if confs else base_result.mean_confidence

        if self.telemetry is not None:
            self.telemetry.log_call(
                stage="extract_strip_ocr",
                provider="local",
                model="rapidocr-strip-recovery-v1",
                source_id=source_id,
                call_count=len(dedup_boxes),
                latency_ms=timer.latency_ms,
            )

        ext_label = (
            base_result.extractor
            if "strip_ocr" in base_result.extractor
            else f"{base_result.extractor}+strip_ocr"
        )
        return base_result.model_copy(
            update={
                "extractor": ext_label,
                "units": units,
                "mean_confidence": round(mean_c, 4),
            }
        )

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
