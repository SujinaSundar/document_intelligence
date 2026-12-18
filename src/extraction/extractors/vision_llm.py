"""Stage 3 Vision LLM escalation extractor (Gemini 2.5 Flash or local Ollama qwen2.5vl:7b)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import threading
import time
from typing import Any, Literal

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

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
from src.llm_utils import post_gemini_generate_json
from src.telemetry import StageTimer, TelemetryLogger

logger = logging.getLogger(__name__)

EXTRACTOR_NAME = "vision_llm"
DEFAULT_RATE_LIMIT_BACKOFF_SEC = 8.0


class _SharedRateLimiter:
    """Thread-safe RPM + concurrency limiter for cloud Vision LLM calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed_at: dict[str, float] = {}
        self._semaphores: dict[tuple[str, int], threading.Semaphore] = {}

    def get_semaphore(self, provider: str, max_concurrency: int) -> threading.Semaphore:
        key = (provider, max(1, int(max_concurrency)))
        with self._lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = threading.Semaphore(key[1])
                self._semaphores[key] = sem
            return sem

    def wait_slot(self, provider: str, rpm_limit: int) -> float:
        """Reserve next rate-limited time slot cleanly without holding the lock across sleep."""
        if rpm_limit <= 0:
            return 0.0
        min_interval = 60.0 / float(rpm_limit)
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed_at.get(provider, 0.0))
            self._next_allowed_at[provider] = scheduled + min_interval
            wait_sec = max(0.0, scheduled - now)
        if wait_sec > 0.0:
            time.sleep(wait_sec)
        return wait_sec

    def reset(self) -> None:
        with self._lock:
            self._next_allowed_at.clear()
            self._semaphores.clear()


_GLOBAL_VLM_LIMITER = _SharedRateLimiter()
_MAX_SPLIT_DEPTH = 2  # a dense page is split into at most 4 strips


def _remap_crop_result(
    res: PageExtractionResult, cx0: int, cy0: int, crop_w: int, crop_h: int, img_width: int, img_height: int
) -> PageExtractionResult:
    """Project bboxes extracted from a crop back into the full-page pixel frame."""

    def remap(box: BBox | None) -> BBox | None:
        if box is None:
            return None
        x0, y0, x1, y1 = box.to_image_px(crop_w, crop_h)
        return BBox(
            x0=float(cx0 + x0), y0=float(cy0 + y0), x1=float(cx0 + x1), y1=float(cy0 + y1),
            coord_space="image_px", width=float(img_width), height=float(img_height),
        )

    return res.model_copy(
        update={
            "units": [u.model_copy(update={"bbox_json": remap(u.bbox_json)}) for u in res.units],
            "tables": [t.model_copy(update={"bbox_json": remap(t.bbox_json)}) for t in res.tables],
        }
    )


class VisionLLMUnavailableError(RuntimeError):
    """Raised when no Vision LLM provider is configured/reachable or output fails validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_sec: float | None = None,
        truncated: bool = False,
    ) -> None:
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec
        self.truncated = truncated  # output hit the length limit / stopped mid-JSON (dense page)
        super().__init__(message)


def _parse_retry_after(resp: httpx.Response | None) -> float | None:
    if resp is None:
        return None
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        parsed = float(raw.strip())
    except ValueError:
        return None
    return max(5.0, min(15.0, parsed))


def _coerce_heading_path(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return " > ".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def _coerce_bbox_norm(value: Any) -> list[float]:
    fallback = [0.0, 0.0, 1.0, 1.0]
    current = value
    while isinstance(current, (list, tuple)) and len(current) == 1 and isinstance(current[0], (list, tuple)):
        current = current[0]
    if not isinstance(current, (list, tuple)) or len(current) != 4:
        return fallback
    try:
        nums = [float(v) for v in current]
    except (TypeError, ValueError):
        return fallback
    if not all(math.isfinite(v) for v in nums):
        return fallback
    if any(v > 1.0 for v in nums):
        nums = [v / 1000.0 for v in nums]
    return [max(0.0, min(1.0, v)) for v in nums]


class VisionUnitSchema(BaseModel):
    unit_type: Literal["text", "heading", "footnote", "figure", "chart"] = "text"
    heading_path: str | None = None
    content_text: str
    bbox_norm: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0, 1.0],
        description="Normalized [x0, y0, x1, y1] in 0..1 (or 0..1000 coerced) image coordinates.",
    )

    @field_validator("unit_type", mode="before")
    @classmethod
    def _normalize_unit_type(cls, value: Any) -> str:
        low = str(value or "text").strip().lower()
        if low in {"text", "heading", "footnote", "figure", "chart"}:
            return low
        if low in {"footer", "page_footer", "page_number", "note", "notes"}:
            return "footnote"
        if low in {"header", "page_header", "title", "subtitle", "section", "banner"}:
            return "heading"
        if low in {"diagram", "image", "photo", "illustration", "logo"}:
            return "figure"
        if low in {"graph", "plot", "timeline", "bar_chart", "line_chart"}:
            return "chart"
        return "text"

    @field_validator("heading_path", mode="before")
    @classmethod
    def _normalize_heading_path(cls, value: Any) -> str | None:
        return _coerce_heading_path(value)

    @field_validator("bbox_norm", mode="before")
    @classmethod
    def _normalize_bbox_norm(cls, value: Any) -> list[float]:
        return _coerce_bbox_norm(value)


class VisionTableSchema(BaseModel):
    table_title: str | None = None
    flattened_headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    detected_unit: str | None = None
    bbox_norm: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0, 1.0],
    )

    @field_validator("bbox_norm", mode="before")
    @classmethod
    def _normalize_bbox_norm(cls, value: Any) -> list[float]:
        return _coerce_bbox_norm(value)


class VisionPageSchema(BaseModel):
    """Strict Pydantic schema enforced on Vision LLM structured output."""

    units: list[VisionUnitSchema] = Field(default_factory=list)
    tables: list[VisionTableSchema] = Field(default_factory=list)
    confidence: float = Field(default=0.92, ge=0.0, le=1.0)


_XY_BOX, _YX_BOX = "[x0,y0,x1,y1]", "[ymin,xmin,ymax,xmax]"

_VISION_PROMPT = (
    "Extract ALL text, headings, footnotes, tables, and chart/figure values from this document page "
    "into strict JSON matching the schema: "
    "{'units': [{'unit_type': 'text|heading|footnote|figure|chart', 'heading_path': str|null, "
    "'content_text': str, 'bbox_norm': [x0,y0,x1,y1]}], "
    "'tables': [{'table_title': str|null, 'flattened_headers': [str], 'rows': [[str]], "
    "'detected_unit': str|null, 'bbox_norm': [x0,y0,x1,y1]}], 'confidence': float}. "
    "Coordinates in bbox_norm are 0..1000. Preserve exact numbers, currency signs, and chart labels. "
    "Every word and number printed on the page must appear in 'units' as text, including the titles, labels, "
    "legends and values inside charts and graphics (pie, donut, treemap, KPI tiles, infographics); never skip a "
    "graphic because it has no axes. "
    "EVERY graphic that shows numbers gets its own entry in 'tables', one per graphic, never merged with a "
    "neighbour: a pie/donut/gauge, even one showing a single figure (rows like ['HMT', 'value', '15.1%'] and "
    "['HMT', 'change vs 2023/24', '-1.5%']), a treemap (one row per box), a KPI tile, as well as every bar/line chart. "
    "Keep every table's row-label column (the first column naming each row, e.g. 'Core department and agencies', "
    "'Total'), even when its header cell is blank: give it the header 'Row' and never drop it. "
    "For tables with multi-row or spanning headers, align every row value strictly to its exact leaf column "
    "(combine group + leaf header into flattened_headers without shifting columns or dropping trailing cells). "
    "For any embedded chart, bar/line plot, pie/donut/treemap chart, color-coded timeline/Gantt matrix, or figure "
    "with plotted data, "
    "ALSO extract its exact values (e.g., start-end range and color-legend series) into 'tables' "
    "as a structured (category / x_axis, series_name, value) table with headers like ['category', 'series_name', 'value'] "
    "(or ['x_axis', 'series_name', 'value']) and set 'table_title' to the chart heading. "
    "Copy a value printed on the chart (a data label) exactly; a value that is NOT printed and that you read off "
    "the axis scale or a bar/line/point position gets a leading '~' (e.g. '~25000'). "
    "For a diagram of boxes joined by lines or arrows (org chart, governance/reporting structure, flowchart, "
    "flow diagram), emit ONE unit with unit_type 'figure' whose content_text has three parts: "
    "(1) the figure title on the first line; "
    "(2) the boxes as an indented outline, one line per box as '- <box text>', each box indented 2 spaces under "
    "the box it mainly hangs from (a box fed by several boxes goes at the top level); "
    "(3) a line 'Links:' followed by EVERY line or arrow in the diagram, one per line as "
    "'- <from box> -> <to box>', using '<->' for a two-way arrow and '--' for a line with no direction, and "
    "adding the line's meaning in parentheses when a key/legend or text on the line gives it, e.g. "
    "'- Audit Committee -> Board (reporting to)'. "
    "A line that joins several boxes (a shared bus or merge) gives one link per box it connects. "
    "Keep every box's full text exactly as written, and do not also emit the diagram's boxes as separate text units."
)


def reply_boxes_are_y_first(raw_json: dict[str, Any]) -> bool:
    """Whether a Gemini reply used the [ymin,xmin,ymax,xmax] order it was asked for. It sometimes answers x-first
    instead. On the upright page image a long line of text is wider than tall, so the order in which most long
    lines come out wide is the order the model used."""
    # shortcut: assumes most long lines are horizontal; a page of mostly vertical text would need OCR boxes to decide
    wide_if_yx = tall_if_yx = 0
    for u in raw_json.get("units") or []:
        box = u.get("bbox_norm") if isinstance(u, dict) else None
        text = str(u.get("content_text") or "") if isinstance(u, dict) else ""
        if not (isinstance(box, list) and len(box) == 4 and len(text.strip()) >= 12 and "\n" not in text.strip()):
            continue
        try:
            dy, dx = abs(float(box[2]) - float(box[0])), abs(float(box[3]) - float(box[1]))
        except (TypeError, ValueError):
            continue
        wide_if_yx += dx > 2 * dy
        tall_if_yx += dy > 2 * dx
    return not (tall_if_yx >= 3 and tall_if_yx > 2 * wide_if_yx)


def _norm_bbox(coords: list[float], img_w: int, img_h: int) -> BBox:
    if len(coords) != 4:
        return BBox(x0=0.0, y0=0.0, x1=1000.0, y1=1000.0, coord_space="norm_1000", width=float(img_w), height=float(img_h))
    vals = [float(v) for v in coords]
    # Coerced VisionUnitSchema/VisionTableSchema bbox_norm values live in 0..1; project to BBox norm_1000.
    scale = 1000.0 if all(0.0 <= v <= 1.0 for v in vals) else 1.0
    x0, y0, x1, y1 = [max(0.0, min(1000.0, v * scale)) for v in vals]
    return BBox(
        x0=min(x0, x1),
        y0=min(y0, y1),
        x1=max(x0, x1),
        y1=max(y0, y1),
        coord_space="norm_1000",
        width=float(img_w),
        height=float(img_h),
    )


_PERIOD_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}(?:\s*[-–/]\s*\d{2,4})?\b")
_NUMERIC_CELL_RE = re.compile(r"^[(\-–]?\s*[£$€]?\s*[\d,.]+\s*(?:%|[mkb]n?|bn)?\s*\)?$", re.IGNORECASE)


def _norm_period_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("–", "-").replace("—", "-")).strip().lower()


def _period_tokens(text: str) -> set[str]:
    return {re.sub(r"\s+", "", t) for t in _PERIOD_TOKEN_RE.findall(_norm_period_text(text))}


_CHART_ESTIMATE_NOTE = "(values marked ~ are read off the chart's scale, not printed)"
_ESTIMATE_CELL_RE = re.compile(r"^~\s*[-(]?\s*[£$€]?\s*\d")


def drop_copied_estimate_series(tables: list[ExtractedTable]) -> None:
    """Drop a chart series whose every value is a '~' estimate equal to another series' value at the same x:
    the model filled a legend entry that has no plotted line by copying the line it can see."""
    for t in tables:
        if t.col_count != 3:
            continue
        series: dict[str, dict[str, str]] = {}
        for x, name, val in (r for r in t.rows_json if len(r) == 3):
            series.setdefault(name, {})[x] = str(val).strip()
        copies = {
            name for name, pts in series.items()
            if all(_ESTIMATE_CELL_RE.match(v) for v in pts.values())
            and any(
                other != name and {x: v.lstrip("~") for x, v in pts.items()} == {x: o.lstrip("~") for x, o in opts.items()}
                for other, opts in series.items()
            )
        }
        if copies and len(copies) < len(series):
            t.rows_json = [r for r in t.rows_json if not (len(r) == 3 and r[1] in copies)]
            t.row_count = len(t.rows_json)
            t.markdown_text = table_to_markdown(t.flattened_headers, t.rows_json)


def apply_chart_estimate_notes(tables: list[ExtractedTable]) -> None:
    """A chart table whose values the model read off the scale ('~25000') says so in its title, so the
    chunk never presents them as printed amounts."""
    for t in tables:
        if any(_ESTIMATE_CELL_RE.match(str(cell).strip()) for row in t.rows_json for cell in row):
            if _CHART_ESTIMATE_NOTE not in (t.table_title or ""):
                t.table_title = f"{t.table_title} {_CHART_ESTIMATE_NOTE}" if t.table_title else _CHART_ESTIMATE_NOTE


def apply_page_period_labels(units: list[ExtractedUnit], tables: list[ExtractedTable]) -> None:
    """Label current values that carry no period with the one other period the page itself prints.

    A figure or table that labels only its comparatives (e.g. '(£157m 2023-24)', 'Prior Year 2023-24') leaves its
    current period implied. Label it only when the page's own text (title, headings, header/footer) prints exactly
    one period besides the comparatives', and name that text as the source. Otherwise leave it unlabelled.
    """
    page_lines = [u.content_text for u in units if u.unit_type not in {"figure", "chart"}]
    page_lines += [t.table_title for t in tables if t.table_title]

    def _current(target_text: str) -> tuple[str, str] | None:
        comparatives = _period_tokens(target_text)
        if not comparatives:
            return None
        found: dict[str, tuple[str, str]] = {}
        for line in page_lines:
            for raw in _PERIOD_TOKEN_RE.findall(line):
                tok = re.sub(r"\s+", "", _norm_period_text(raw))
                if tok not in comparatives:
                    found.setdefault(tok, (raw.strip(), line.strip()))
        return next(iter(found.values())) if len(found) == 1 else None

    for t in tables:
        hit = _current(" ".join(t.flattened_headers))
        if hit is None:
            continue
        period, source = hit
        new_headers = list(t.flattened_headers)
        for c, header in enumerate(t.flattened_headers):
            cells = [r[c].strip() for r in t.rows_json if c < len(r) and r[c].strip() not in {"", "-", "–", "—"}]
            numeric = sum(1 for v in cells if _NUMERIC_CELL_RE.match(v))
            if _period_tokens(header) or re.search(r"\bnotes?\b", header, re.IGNORECASE):
                continue
            if not cells or numeric * 2 < len(cells):
                continue
            new_headers[c] = f"{header} [{period}, period from page]".strip()
        if new_headers != t.flattened_headers:
            t.flattened_headers = new_headers
            t.table_title = f"{t.table_title} (Period source: {source})" if t.table_title else f"Period source: {source}"
            t.markdown_text = table_to_markdown(new_headers, t.rows_json)
    for u in units:
        if u.unit_type not in {"figure", "chart"}:
            continue
        hit = _current(u.content_text)
        if hit is None:
            continue
        lines = u.content_text.splitlines()
        lines.insert(1, f"Values without a period are for {hit[0]} [period from page: {hit[1]}]")
        u.content_text = "\n".join(lines)


class VisionLLMExtractor:
    """Escalation extractor calling Gemini or Ollama Vision with strict Pydantic validation and max_retries=1."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        http_client: httpx.Client | None = None,
        *,
        prompt: str | None = None,
        schema_cls: type[VisionPageSchema] = VisionPageSchema,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self._http_client = http_client
        self.prompt = prompt or _VISION_PROMPT
        self.schema_cls = schema_cls

    def _active_provider_and_model(self) -> tuple[bool, str, str]:
        use_gemini = bool(not self.settings.local_only and self.settings.gemini_api_key.strip())
        provider = "gemini" if use_gemini else "ollama"
        gemini_model = self.settings.gemini_vision_model.strip() or self.settings.gemini_model
        model = gemini_model if use_gemini else self.settings.ollama_vision_model
        return use_gemini, provider, model

    def cache_fingerprint(self) -> str:
        """Return deterministic fingerprint including model, prompt hash, and Pydantic schema hash."""
        _, provider, model = self._active_provider_and_model()
        prompt_hash = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()
        schema_json = json.dumps(self.schema_cls.model_json_schema(), sort_keys=True, separators=(",", ":"))
        schema_hash = hashlib.sha256(schema_json.encode("utf-8")).hexdigest()
        return compute_config_fingerprint(
            {
                "extractor": EXTRACTOR_NAME,
                "provider": provider,
                "model": model,
                "prompt_hash": prompt_hash,
                "schema_hash": schema_hash,
                "vision_max_retries": self.settings.vision_max_retries,
                "colored_matrix_version": "v5",
                # Gemini replies are requested y-first and converted (see _call_gemini); Ollama keys stay unchanged
                **({"bbox_order": "gemini_yxyx_v2"} if provider == "gemini" else {}),
                "period_labels": "page_period_v1",  # cached results predate apply_page_period_labels
                "estimate_series": "copy_drop_v1",  # cached results predate drop_copied_estimate_series
            }
        )

    def extract_page_png(
        self,
        png_bytes: bytes,
        *,
        physical_page_num: int,
        img_width: int,
        img_height: int,
        source_id: Any = None,
    ) -> PageExtractionResult:
        """Extract structured page content via Gemini (primary) or Ollama (LOCAL_ONLY/fallback).

        Ollama: each configured model in turn (primary, then OLLAMA_VISION_FALLBACK_MODELS); when a model's output
        is cut off on a dense page, the page is split into horizontal strips before moving to the next model.
        """
        use_gemini, _, model = self._active_provider_and_model()
        kw: dict[str, Any] = {"physical_page_num": physical_page_num, "source_id": source_id}
        if use_gemini:
            return self._extract_page_once(png_bytes, model=model, img_width=img_width, img_height=img_height, **kw)

        errors: list[str] = []
        truncated = False
        for m in self._ollama_models():
            try:
                return self._extract_page_once(png_bytes, model=m, img_width=img_width, img_height=img_height, **kw)
            except VisionLLMUnavailableError as exc:
                errors.append(f"{m}: {exc}")
                truncated = truncated or exc.truncated
                if not exc.truncated:
                    continue
                logger.warning("Vision LLM output cut off on page %s via ollama/%s; splitting page", physical_page_num, m)
                try:
                    return self._extract_in_strips(png_bytes, model=m, depth=1, **kw)
                except VisionLLMUnavailableError as split_exc:
                    errors.append(f"{m} (split): {split_exc}")
        raise VisionLLMUnavailableError(
            "Vision LLM extraction failed via ollama: " + " | ".join(errors), truncated=truncated
        )

    def _ollama_models(self) -> list[str]:
        models = [self.settings.ollama_vision_model]
        for m in self.settings.ollama_vision_fallback_models.split(","):
            if m.strip() and m.strip() not in models:
                models.append(m.strip())
        return models

    def _extract_in_strips(
        self, png_bytes: bytes, *, model: str, depth: int, physical_page_num: int, source_id: Any
    ) -> PageExtractionResult:
        """Split at the emptiest row near the middle (never through a text line) and extract each strip."""
        img = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise VisionLLMUnavailableError("cannot decode page image for splitting")
        h, w = img.shape[:2]
        ink = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128).sum(axis=1)
        lo, hi = int(h * 0.35), int(h * 0.65)
        quiet = np.flatnonzero(ink[lo:hi] == ink[lo:hi].min()) + lo
        cut = int(quiet[np.argmin(np.abs(quiet - h // 2))])  # emptiest row closest to the middle
        parts: list[PageExtractionResult] = []
        for y0, y1 in ((0, cut), (cut, h)):
            ok, enc = cv2.imencode(".png", img[y0:y1])
            if not ok:
                raise VisionLLMUnavailableError("cannot encode page strip")
            strip = enc.tobytes()
            try:
                res = self._extract_page_once(
                    strip, model=model, physical_page_num=physical_page_num, img_width=w, img_height=y1 - y0,
                    source_id=source_id,
                )
            except VisionLLMUnavailableError as exc:
                if not exc.truncated or depth >= _MAX_SPLIT_DEPTH:
                    raise
                res = self._extract_in_strips(
                    strip, model=model, depth=depth + 1, physical_page_num=physical_page_num, source_id=source_id
                )
            parts.append(_remap_crop_result(res, 0, y0, w, y1 - y0, w, h))
        return parts[0].model_copy(
            update={
                "extractor": f"{parts[0].extractor.removesuffix('_split')}_split",
                "units": [u for p in parts for u in p.units],
                "tables": [t for p in parts for t in p.tables],
                "mean_confidence": min(p.mean_confidence for p in parts),
                "has_figure_or_chart": any(p.has_figure_or_chart for p in parts),
                "raw_metadata": {**parts[0].raw_metadata, "split_rows": [cut]},
            }
        )

    def _extract_page_once(
        self,
        png_bytes: bytes,
        *,
        model: str,
        physical_page_num: int,
        img_width: int,
        img_height: int,
        source_id: Any = None,
    ) -> PageExtractionResult:
        """One model, up to 1 + vision_max_retries attempts (retries get a compact hint and, on Ollama, 2x budget)."""
        use_gemini, provider, _ = self._active_provider_and_model()

        max_attempts = 1 + self.settings.vision_max_retries  # max_retries=1 -> at most 2 attempts
        last_error: Exception | None = None

        for attempt in range(max_attempts):
            timer = StageTimer()
            input_tokens = 0
            output_tokens = 0
            finish_reason = "stop"
            try:
                with timer:
                    if use_gemini:
                        if self._http_client is None:
                            sem = _GLOBAL_VLM_LIMITER.get_semaphore(
                                provider, self.settings.vlm_max_concurrency
                            )
                            with sem:
                                _GLOBAL_VLM_LIMITER.wait_slot(provider, self.settings.vlm_rpm_limit)
                                raw_json, input_tokens, output_tokens, finish_reason = self._call_gemini(
                                    png_bytes,
                                    model=model,
                                    compact_hint=(attempt > 0),
                                )
                        else:
                            raw_json, input_tokens, output_tokens, finish_reason = self._call_gemini(
                                png_bytes,
                                model=model,
                                compact_hint=(attempt > 0),
                            )
                    else:
                        raw_json, input_tokens, output_tokens, finish_reason = self._call_ollama(
                            png_bytes,
                            model=model,
                            compact_hint=(attempt > 0),
                        )

                if self.telemetry is not None:
                    self.telemetry.log_call(
                        stage="extract_vision_llm",
                        provider=provider,
                        model=model,
                        source_id=source_id,
                        call_count=1,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        latency_ms=timer.latency_ms,
                    )

                if finish_reason.lower() in {"length", "max_tokens"}:
                    raise VisionLLMUnavailableError(
                        f"Vision LLM truncated output (finish_reason={finish_reason})", truncated=True
                    )

                parsed = self.schema_cls.model_validate(raw_json)
                result = self._to_page_result(
                    parsed,
                    physical_page_num=physical_page_num,
                    provider=provider,
                    model=model,
                    img_w=img_width,
                    img_h=img_height,
                )
                if result.tables:
                    from src.extraction.extractors.colored_matrix import reconcile_colored_matrix_tables

                    result = reconcile_colored_matrix_tables(png_bytes, result)
                return result
            except (VisionLLMUnavailableError, ValidationError, httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                if status_code is None and isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    status_code = exc.response.status_code
                err_str = str(exc)
                is_transient = (
                    status_code in {429, 503}
                    or "HTTP 429" in err_str
                    or "HTTP 503" in err_str
                    or isinstance(exc, httpx.TimeoutException)
                )

                logger.warning(
                    "Vision LLM attempt %d/%d failed via %s/%s: %s",
                    attempt + 1,
                    max_attempts,
                    provider,
                    model,
                    exc,
                )
                if attempt + 1 >= max_attempts:
                    break
                if is_transient:
                    retry_after = getattr(exc, "retry_after_sec", None)
                    backoff_sec = (
                        float(retry_after)
                        if retry_after is not None
                        else DEFAULT_RATE_LIMIT_BACKOFF_SEC
                    )
                    logger.warning(
                        "Vision LLM transient error (HTTP %s) via %s/%s; sleeping %.1fs before retry",
                        status_code or "429/503",
                        provider,
                        model,
                        backoff_sec,
                    )
                    time.sleep(backoff_sec)

        raise VisionLLMUnavailableError(
            f"Vision LLM extraction failed after {max_attempts} attempt(s) via {provider}/{model}: {last_error}",
            truncated=bool(getattr(last_error, "truncated", False)),
        )

    def extract_region_png(
        self,
        png_bytes: bytes,
        crop_box: tuple[int, int, int, int],
        *,
        physical_page_num: int,
        img_width: int,
        img_height: int,
        source_id: Any = None,
    ) -> PageExtractionResult:
        """Crop a localized failing region, call Vision LLM, and remap bboxes to full-page coordinates."""
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return self.extract_page_png(
                png_bytes,
                physical_page_num=physical_page_num,
                img_width=img_width,
                img_height=img_height,
                source_id=source_id,
            )
        h, w = img.shape[:2]
        cx0 = max(0, min(w - 1, int(crop_box[0])))
        cy0 = max(0, min(h - 1, int(crop_box[1])))
        cx1 = max(cx0 + 1, min(w, int(crop_box[2])))
        cy1 = max(cy0 + 1, min(h, int(crop_box[3])))
        crop_img = img[cy0:cy1, cx0:cx1]
        ok, encoded = cv2.imencode(".png", crop_img)
        if not ok:
            return self.extract_page_png(
                png_bytes,
                physical_page_num=physical_page_num,
                img_width=img_width,
                img_height=img_height,
                source_id=source_id,
            )
        crop_bytes = encoded.tobytes()
        crop_h, crop_w = crop_img.shape[:2]
        res = self.extract_page_png(
            crop_bytes,
            physical_page_num=physical_page_num,
            img_width=crop_w,
            img_height=crop_h,
            source_id=source_id,
        )

        return _remap_crop_result(res, cx0, cy0, crop_w, crop_h, img_width, img_height).model_copy(
            update={
                "extractor": f"{res.extractor}_crop",
                "raw_metadata": {**res.raw_metadata, "crop_box": [cx0, cy0, cx1, cy1]},
            }
        )

    def _call_gemini(
        self,
        png_bytes: bytes,
        *,
        model: str,
        compact_hint: bool,
    ) -> tuple[dict[str, Any], int, int, str]:
        # Gemini is trained on [ymin, xmin, ymax, xmax] boxes and drifts back to that order mid-page when asked
        # for [x0,y0,x1,y1] (Financial.pdf p200). Ask for its native order and convert the reply to x-first.
        yx_boxes = _XY_BOX in self.prompt
        prompt = self.prompt.replace(_XY_BOX, _YX_BOX) if yx_boxes else self.prompt
        prompt += " Keep prose concise so JSON is never truncated." if compact_hint else ""
        parts: list[dict[str, Any]] = [
            {"text": prompt},
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": base64.b64encode(png_bytes).decode("ascii"),
                }
            },
        ]
        try:
            raw_json, in_tok, out_tok, finish = post_gemini_generate_json(
                api_key=self.settings.gemini_api_key,
                model=model,
                parts=parts,
                max_output_tokens=8192,
                timeout=90.0,
                http_client=self._http_client,
            )
        except httpx.HTTPStatusError as exc:
            raise VisionLLMUnavailableError(
                str(exc),
                status_code=exc.response.status_code if exc.response is not None else None,
                retry_after_sec=_parse_retry_after(exc.response),
            ) from exc
        except ValueError as exc:
            raise VisionLLMUnavailableError(str(exc)) from exc
        if yx_boxes and isinstance(raw_json, dict) and reply_boxes_are_y_first(raw_json):
            for key in ("units", "tables"):
                for item in raw_json.get(key) or []:
                    box = item.get("bbox_norm") if isinstance(item, dict) else None
                    if isinstance(box, list) and len(box) == 4:
                        item["bbox_norm"] = [box[1], box[0], box[3], box[2]]
        return raw_json, in_tok, out_tok, finish

    def _call_ollama(
        self,
        png_bytes: bytes,
        *,
        model: str,
        compact_hint: bool,
    ) -> tuple[dict[str, Any], int, int, str]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        prompt = self.prompt + (" Be concise to fit within output budget." if compact_hint else "")
        body = {
            "model": model,
            "stream": False,
            "format": self.schema_cls.model_json_schema(),
            "options": {
                "temperature": 0.0,
                # configured values are ceilings: the shared GPU server rejects num_ctx > 16384 / num_predict > 4096
                "num_ctx": self.settings.ollama_num_ctx,
                "num_predict": self.settings.ollama_num_predict,
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(png_bytes).decode("ascii")],
                }
            ],
        }
        client = self._http_client or httpx.Client(timeout=300.0)  # local models on a shared GPU can take >90 s per dense page
        close_client = self._http_client is None
        try:
            resp = client.post(url, json=body)
            if resp.status_code >= 400:
                raise VisionLLMUnavailableError(
                    f"Ollama HTTP {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    retry_after_sec=_parse_retry_after(resp),
                )
            data = resp.json()
        finally:
            if close_client:
                client.close()

        finish_reason = str(data.get("done_reason") or "stop")
        content = str((data.get("message") or {}).get("content") or "").strip()
        in_tok = int(data.get("prompt_eval_count", 0))
        out_tok = int(data.get("eval_count", 0))
        if finish_reason.lower() == "length":
            raise VisionLLMUnavailableError(
                f"Ollama output hit the length limit after {out_tok} tokens", truncated=True
            )
        try:
            return json.loads(content), in_tok, out_tok, finish_reason
        except json.JSONDecodeError as exc:  # stopped mid-JSON: treat like a cut-off dense page
            raise VisionLLMUnavailableError(f"Ollama returned incomplete JSON: {exc}", truncated=True) from exc

    @staticmethod
    def _to_page_result(
        parsed: VisionPageSchema,
        *,
        physical_page_num: int,
        provider: str,
        model: str,
        img_w: int,
        img_h: int,
    ) -> PageExtractionResult:
        units = [
            ExtractedUnit(
                unit_type=u.unit_type,
                heading_path=u.heading_path,
                content_text=u.content_text.strip(),
                bbox_json=_norm_bbox(u.bbox_norm, img_w, img_h),
                confidence=parsed.confidence,
                extractor=EXTRACTOR_NAME,
            )
            for u in parsed.units
            if u.content_text.strip()
        ]
        tables: list[ExtractedTable] = []
        for t in parsed.tables:
            col_count = max(
                [len(t.flattened_headers), *(len(r) for r in t.rows)],
                default=0,
            )
            if col_count == 0:
                continue
            headers = [
                t.flattened_headers[i] if i < len(t.flattened_headers) else f"col_{i + 1}"
                for i in range(col_count)
            ]
            rows = [[r[i] if i < len(r) else "" for i in range(col_count)] for r in t.rows]
            tables.append(
                ExtractedTable(
                    table_title=t.table_title,
                    flattened_headers=headers,
                    rows_json=rows,
                    markdown_text=table_to_markdown(headers, rows),
                    detected_unit=t.detected_unit or detect_table_unit(t.table_title, *headers),
                    row_count=len(rows),
                    col_count=col_count,
                    integrity_status="valid",
                    bbox_json=_norm_bbox(t.bbox_norm, img_w, img_h),
                    confidence=parsed.confidence,
                    extractor=EXTRACTOR_NAME,
                )
            )
        apply_page_period_labels(units, tables)
        drop_copied_estimate_series(tables)
        apply_chart_estimate_notes(tables)
        has_fig = any(u.unit_type in {"figure", "chart"} for u in units)
        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=EXTRACTOR_NAME,
            extractor_version=f"{provider}:{model}",
            units=units,
            tables=tables,
            mean_confidence=parsed.confidence,
            has_figure_or_chart=has_fig,
        )
