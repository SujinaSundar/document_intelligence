"""Stage 2 primary layout/table OCR extractor via Azure Document Intelligence F0."""

from __future__ import annotations

import time
from typing import Any

import httpx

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

EXTRACTOR_NAME = "azure_layout"
EXTRACTOR_VERSION = "azure-prebuilt-layout-2024-11-30"


class AzureQuotaOrOutageError(RuntimeError):
    """Raised when Azure Document Intelligence is unconfigured, rate-limited, or unavailable."""


def _polygon_to_bbox(polygon: list[float] | None, img_w: int, img_h: int) -> BBox | None:
    if not polygon or len(polygon) < 4:
        return None
    xs = polygon[0::2]
    ys = polygon[1::2]
    return BBox(
        x0=float(min(xs)),
        y0=float(min(ys)),
        x1=float(max(xs)),
        y1=float(max(ys)),
        coord_space="image_px",
        width=float(img_w),
        height=float(img_h),
    )


class AzureLayoutExtractor:
    """Calls Azure Document Intelligence prebuilt-layout on 300-DPI PNG pages."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self._http_client = http_client

    def is_configured(self) -> bool:
        return bool(
            not self.settings.local_only
            and self.settings.azure_doc_intel_endpoint.strip()
            and self.settings.azure_doc_intel_key.strip()
        )

    def cache_fingerprint(self) -> str:
        """Return deterministic configuration fingerprint for Azure Layout caching (no secrets)."""
        return compute_config_fingerprint(
            {
                "extractor": EXTRACTOR_NAME,
                "extractor_version": EXTRACTOR_VERSION,
                "api_version": "2024-11-30",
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
        """Analyze a 300-DPI PNG page via Azure Document Intelligence prebuilt-layout."""
        if not self.is_configured():
            raise AzureQuotaOrOutageError("Azure Document Intelligence disabled or unconfigured")

        endpoint = self.settings.azure_doc_intel_endpoint.rstrip("/")
        url = (
            f"{endpoint}/documentintelligence/documentModels/"
            "prebuilt-layout:analyze?api-version=2024-11-30"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self.settings.azure_doc_intel_key,
            "Content-Type": "image/png",
        }

        timer = StageTimer()
        with timer:
            client = self._http_client or httpx.Client(timeout=45.0)
            close_client = self._http_client is None
            try:
                resp = client.post(url, headers=headers, content=png_bytes)
                if resp.status_code in {402, 429} or resp.status_code >= 500:
                    raise AzureQuotaOrOutageError(
                        f"Azure Layout HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                if resp.status_code not in {200, 202}:
                    raise AzureQuotaOrOutageError(
                        f"Azure Layout unexpected HTTP {resp.status_code}: {resp.text[:300]}"
                    )

                if resp.status_code == 200:
                    payload = resp.json()
                else:
                    op_url = resp.headers.get("Operation-Location") or resp.headers.get("operation-location")
                    if not op_url:
                        raise AzureQuotaOrOutageError("Azure Layout 202 missing Operation-Location")
                    payload = self._poll_operation(client, op_url)
            except httpx.HTTPError as exc:
                raise AzureQuotaOrOutageError(f"Azure Layout HTTP transport error: {exc}") from exc
            finally:
                if close_client:
                    client.close()

        result = self._parse_analyze_result(
            payload.get("analyzeResult", payload),
            physical_page_num=physical_page_num,
            img_w=img_width,
            img_h=img_height,
        )
        if self.telemetry is not None:
            self.telemetry.log_call(
                stage="extract_azure_layout",
                provider="azure",
                model=EXTRACTOR_VERSION,
                source_id=source_id,
                call_count=1,
                latency_ms=timer.latency_ms,
            )
        return result

    def _poll_operation(self, client: httpx.Client, op_url: str) -> dict[str, Any]:
        headers = {"Ocp-Apim-Subscription-Key": self.settings.azure_doc_intel_key}
        for _ in range(30):
            poll_resp = client.get(op_url, headers=headers)
            if poll_resp.status_code in {429} or poll_resp.status_code >= 500:
                raise AzureQuotaOrOutageError(f"Azure poll HTTP {poll_resp.status_code}")
            data = poll_resp.json()
            status = str(data.get("status", "")).lower()
            if status == "succeeded":
                return data
            if status in {"failed", "canceled"}:
                raise AzureQuotaOrOutageError(f"Azure analysis failed: {data.get('error')}")
            time.sleep(1.0)
        raise AzureQuotaOrOutageError("Azure Layout polling timed out")

    @staticmethod
    def _parse_analyze_result(
        analyze_result: dict[str, Any],
        *,
        physical_page_num: int,
        img_w: int,
        img_h: int,
    ) -> PageExtractionResult:
        pages = analyze_result.get("pages") or [{}]
        page_obj = pages[0] if pages else {}
        word_confs = [
            float(w.get("confidence", 0.95))
            for w in page_obj.get("words", [])
            if w.get("confidence") is not None
        ]
        mean_conf = sum(word_confs) / len(word_confs) if word_confs else 0.93

        tables: list[ExtractedTable] = []
        table_bboxes: list[BBox] = []
        for tbl in analyze_result.get("tables", []):
            row_count = int(tbl.get("rowCount", 0))
            col_count = int(tbl.get("columnCount", 0))
            if row_count <= 0 or col_count <= 0:
                continue
            grid = [["" for _ in range(col_count)] for _ in range(row_count)]
            header_rows: set[int] = set()
            for cell in tbl.get("cells", []):
                r = int(cell.get("rowIndex", 0))
                c = int(cell.get("columnIndex", 0))
                if 0 <= r < row_count and 0 <= c < col_count:
                    grid[r][c] = str(cell.get("content", "")).strip()
                    if cell.get("kind") == "columnHeader":
                        header_rows.add(r)
            header_idx = sorted(header_rows) if header_rows else [0]
            headers = [
                " ".join(grid[r][c] for r in header_idx if grid[r][c]).strip() or f"col_{c + 1}"
                for c in range(col_count)
            ]
            data_rows = [grid[r] for r in range(row_count) if r not in header_idx]
            regions = tbl.get("boundingRegions") or []
            tbbox = _polygon_to_bbox(regions[0].get("polygon") if regions else None, img_w, img_h)
            if tbbox is not None:
                table_bboxes.append(tbbox)
            tables.append(
                ExtractedTable(
                    flattened_headers=headers,
                    rows_json=data_rows,
                    markdown_text=table_to_markdown(headers, data_rows),
                    detected_unit=detect_table_unit(*headers),
                    row_count=len(data_rows),
                    col_count=col_count,
                    integrity_status="valid",
                    bbox_json=tbbox,
                    confidence=round(mean_conf, 4),
                    extractor=EXTRACTOR_NAME,
                )
            )

        units: list[ExtractedUnit] = []
        heading_stack: list[str] = []
        for para in analyze_result.get("paragraphs", []):
            content = str(para.get("content", "")).strip()
            if not content:
                continue
            regions = para.get("boundingRegions") or []
            pbbox = _polygon_to_bbox(regions[0].get("polygon") if regions else None, img_w, img_h)
            if pbbox is not None and any(
                tb.x0 <= (pbbox.x0 + pbbox.x1) / 2 <= tb.x1 and tb.y0 <= (pbbox.y0 + pbbox.y1) / 2 <= tb.y1
                for tb in table_bboxes
            ):
                continue
            role = str(para.get("role", "")).lower()
            unit_type = "text"
            if role in {"title", "sectionheading"}:
                unit_type = "heading"
                heading_stack = [content]
            elif role == "footnote":
                unit_type = "footnote"
            units.append(
                ExtractedUnit(
                    unit_type=unit_type,  # type: ignore[arg-type]
                    heading_path=" > ".join(heading_stack) if heading_stack else None,
                    content_text=content,
                    bbox_json=pbbox,
                    confidence=round(mean_conf, 4),
                    extractor=EXTRACTOR_NAME,
                )
            )

        has_figure = False
        for fig in analyze_result.get("figures", []):
            has_figure = True
            regions = fig.get("boundingRegions") or []
            fbbox = _polygon_to_bbox(regions[0].get("polygon") if regions else None, img_w, img_h)
            caption = str((fig.get("caption") or {}).get("content") or "[Figure region]")
            units.append(
                ExtractedUnit(
                    unit_type="figure",
                    heading_path=" > ".join(heading_stack) if heading_stack else None,
                    content_text=caption,
                    bbox_json=fbbox,
                    confidence=0.75,
                    extractor=EXTRACTOR_NAME,
                )
            )

        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
            units=units,
            tables=tables,
            mean_confidence=round(mean_conf, 4),
            has_figure_or_chart=has_figure,
        )
