"""Stage 3 deterministic completeness validator (uncovered ink, sparse OCR, table anomalies, confidence)."""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.extractors.base import PageExtractionResult


class CompletenessReport(BaseModel):
    """Per-page Stage 3 completeness evaluation output."""

    passed: bool
    needs_escalation: bool
    reasons: list[str] = Field(default_factory=list)
    ink_coverage_ratio: float = 0.0
    extracted_bbox_coverage: float = 1.0
    extracted_chars: int = 0
    mean_confidence: float = 0.0
    table_anomalies: list[str] = Field(default_factory=list)


_PLACEHOLDER_PREFIXES = (
    "[embedded image region",
    "[uncovered graphic",
    "[figure region",
)


def _is_placeholder_text(text: str) -> bool:
    low = text.strip().lower()
    return any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def evaluate_page_completeness(
    result: PageExtractionResult,
    png_bytes: bytes,
    settings: Settings | None = None,
) -> CompletenessReport:
    """Validate extraction completeness against the 300-DPI PNG ink mask and table invariants."""
    cfg = settings or get_settings()

    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return CompletenessReport(
            passed=False,
            needs_escalation=True,
            reasons=["invalid_page_render"],
            ink_coverage_ratio=0.0,
            extracted_bbox_coverage=0.0,
            extracted_chars=0,
            mean_confidence=result.mean_confidence,
        )

    img_h, img_w = gray.shape[:2]
    ink_mask = gray < 225
    # Ignore 4px outer scan margin if image is large enough
    if img_h > 20 and img_w > 20:
        ink_mask[:4, :] = False
        ink_mask[-4:, :] = False
        ink_mask[:, :4] = False
        ink_mask[:, -4:] = False

    ink_coverage_ratio = float(ink_mask.mean())
    total_ink_pixels = int(ink_mask.sum())

    covered_mask = np.zeros_like(ink_mask, dtype=bool)
    extracted_chars = 0

    for unit in result.units:
        is_placeholder = _is_placeholder_text(unit.content_text)
        if not is_placeholder:
            extracted_chars += len("".join(unit.content_text.split()))
        if unit.bbox_json is None:
            continue
        # Placeholders indicate unextracted image/chart areas; do not count them as covered ink.
        if is_placeholder and result.extractor != "vision_llm":
            continue
        x0, y0, x1, y1 = unit.bbox_json.to_image_px(img_w, img_h)
        pad = 4
        covered_mask[max(0, y0 - pad) : min(img_h, y1 + pad), max(0, x0 - pad) : min(img_w, x1 + pad)] = True

    table_anomalies: list[str] = []
    # Pre-count total extracted chars across units + tables so order of multiple tables never matters.
    total_table_chars = sum(
        sum(len("".join(h.split())) for h in tbl.flattened_headers)
        + sum(len("".join(c.split())) for row in tbl.rows_json for c in row)
        for tbl in result.tables
    )
    high_conf_with_text = (
        result.mean_confidence >= 0.90
        and (extracted_chars + total_table_chars) >= cfg.sparse_text_min_chars
    )

    for idx, tbl in enumerate(result.tables):
        header_chars = sum(len("".join(h.split())) for h in tbl.flattened_headers)
        row_chars = sum(len("".join(c.split())) for row in tbl.rows_json for c in row)
        extracted_chars += header_chars + row_chars

        if tbl.bbox_json is not None:
            x0, y0, x1, y1 = tbl.bbox_json.to_image_px(img_w, img_h)
            pad = 6
            covered_mask[
                max(0, y0 - pad) : min(img_h, y1 + pad),
                max(0, x0 - pad) : min(img_w, x1 + pad),
            ] = True

        # (c) Table column-count / empty-cell anomaly checks
        if tbl.col_count <= 0 or tbl.row_count <= 0:
            tbl.integrity_status = "empty_table"
            table_anomalies.append(f"table_{idx}:empty_table")
            continue

        bad_col_rows = [r for r in tbl.rows_json if len(r) != tbl.col_count]
        if bad_col_rows:
            tbl.integrity_status = "anomalous_columns"
            table_anomalies.append(f"table_{idx}:anomalous_columns")
            continue

        total_cells = tbl.row_count * tbl.col_count
        empty_cells = sum(1 for row in tbl.rows_json for cell in row if not cell.strip())
        if total_cells >= 4 and (empty_cells / total_cells) > cfg.table_empty_cell_max_ratio:
            # High-confidence financial statements often contain sparse subtotal/spacer rows.
            # Reserve escalation for completely blank tables or lower-confidence extractions.
            if empty_cells == total_cells or not high_conf_with_text:
                tbl.integrity_status = "high_empty_cells"
                table_anomalies.append(f"table_{idx}:high_empty_cells")
        elif tbl.integrity_status != "valid":
            table_anomalies.append(f"table_{idx}:{tbl.integrity_status}")

    covered_ink_pixels = int((ink_mask & covered_mask).sum())
    extracted_bbox_coverage = (
        round(covered_ink_pixels / total_ink_pixels, 4) if total_ink_pixels > 0 else 1.0
    )

    reasons: list[str] = []
    # (a) Uncovered non-white ink vs extracted bboxes
    if (
        ink_coverage_ratio > cfg.sparse_text_min_ink_ratio
        and extracted_bbox_coverage < cfg.incomplete_bbox_coverage_threshold
    ):
        reasons.append("incomplete_bbox_coverage")

    # (b) < 10 chars with > 1.5% ink
    if (
        extracted_chars < cfg.sparse_text_min_chars
        and ink_coverage_ratio > cfg.sparse_text_min_ink_ratio
    ):
        reasons.append("sparse_text_high_ink")

    # (c) Table integrity anomalies
    if table_anomalies:
        reasons.append("table_anomaly")

    # (d) Low confidence or un-interpreted figure/chart regions
    if (
        result.mean_confidence < cfg.confidence_escalation_threshold
        and ink_coverage_ratio > 0.002
    ):
        reasons.append("low_confidence")

    has_uninterpreted_visual = (
        result.extractor != "vision_llm"
        and (
            result.has_figure_or_chart
            or any(u.unit_type in {"figure", "chart"} for u in result.units)
        )
    )
    if has_uninterpreted_visual:
        reasons.append("figure_or_chart_region")

    needs_escalation = len(reasons) > 0
    return CompletenessReport(
        passed=not needs_escalation,
        needs_escalation=needs_escalation,
        reasons=reasons,
        ink_coverage_ratio=round(ink_coverage_ratio, 6),
        extracted_bbox_coverage=extracted_bbox_coverage,
        extracted_chars=extracted_chars,
        mean_confidence=result.mean_confidence,
        table_anomalies=table_anomalies,
    )
