"""Stage 3 Vision LLM escalation extractor (Gemini 2.5 Flash or local Ollama qwen2.5vl:7b)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import time
from typing import Any, Literal

import httpx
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


class VisionLLMUnavailableError(RuntimeError):
    """Raised when no Vision LLM provider is configured/reachable or output fails validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_sec: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec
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


_VISION_PROMPT = (
    "Extract ALL text, headings, footnotes, tables, and chart/figure values from this document page "
    "into strict JSON matching the schema: "
    "{'units': [{'unit_type': 'text|heading|footnote|figure|chart', 'heading_path': str|null, "
    "'content_text': str, 'bbox_norm': [x0,y0,x1,y1]}], "
    "'tables': [{'table_title': str|null, 'flattened_headers': [str], 'rows': [[str]], "
    "'detected_unit': str|null, 'bbox_norm': [x0,y0,x1,y1]}], 'confidence': float}. "
    "Coordinates in bbox_norm are 0..1000. Preserve exact numbers, currency signs, and chart labels. "
    "For any embedded chart, bar/line plot, or figure with plotted data, ALSO extract its values into 'tables' "
    "as a structured (category / x_axis, series_name, value) table with headers like ['category', 'series_name', 'value'] "
    "(or ['x_axis', 'series_name', 'value']) and set 'table_title' to the chart heading."
)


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
        model = self.settings.gemini_model if use_gemini else self.settings.ollama_vision_model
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
        """Extract structured page content via Gemini (primary) or Ollama (LOCAL_ONLY/fallback)."""
        use_gemini, provider, model = self._active_provider_and_model()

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
                        f"Vision LLM truncated output (finish_reason={finish_reason})"
                    )

                parsed = self.schema_cls.model_validate(raw_json)
                return self._to_page_result(
                    parsed,
                    physical_page_num=physical_page_num,
                    provider=provider,
                    model=model,
                    img_w=img_width,
                    img_h=img_height,
                )
            except (VisionLLMUnavailableError, ValidationError, httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                if status_code is None and isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    status_code = exc.response.status_code
                is_rate_limit = status_code == 429 or "HTTP 429" in str(exc)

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
                if is_rate_limit:
                    retry_after = getattr(exc, "retry_after_sec", None)
                    backoff_sec = (
                        float(retry_after)
                        if retry_after is not None
                        else DEFAULT_RATE_LIMIT_BACKOFF_SEC
                    )
                    logger.warning(
                        "Vision LLM rate-limited (HTTP 429) via %s/%s; sleeping %.1fs before retry",
                        provider,
                        model,
                        backoff_sec,
                    )
                    time.sleep(backoff_sec)

        raise VisionLLMUnavailableError(
            f"Vision LLM extraction failed after {max_attempts} attempt(s) via {provider}/{model}: {last_error}"
        )

    def _call_gemini(
        self,
        png_bytes: bytes,
        *,
        model: str,
        compact_hint: bool,
    ) -> tuple[dict[str, Any], int, int, str]:
        prompt = self.prompt + (" Keep prose concise so JSON is never truncated." if compact_hint else "")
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
            return post_gemini_generate_json(
                api_key=self.settings.gemini_api_key,
                model=model,
                parts=parts,
                max_output_tokens=4096 if not compact_hint else 8192,
                timeout=60.0,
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
            "options": {"temperature": 0.0},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(png_bytes).decode("ascii")],
                }
            ],
        }
        client = self._http_client or httpx.Client(timeout=90.0)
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
        return json.loads(content), in_tok, out_tok, finish_reason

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
