"""Shared extraction schemas and markdown/unit helpers across all Step 2 extractors."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

UnitType = Literal["text", "heading", "footnote", "figure", "chart"]
CoordSpace = Literal["pdf_points", "image_px", "norm_1000"]


class BBox(BaseModel):
    """Axis-aligned bounding box with explicit coordinate space metadata."""

    x0: float
    y0: float
    x1: float
    y1: float
    coord_space: CoordSpace = "image_px"
    width: float = 1000.0
    height: float = 1000.0

    def to_image_px(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        """Project this bounding box onto a target raster image's pixel grid."""
        src_w = self.width if self.width > 0 else float(img_width)
        src_h = self.height if self.height > 0 else float(img_height)
        if self.coord_space == "norm_1000":
            src_w, src_h = 1000.0, 1000.0
        scale_x = float(img_width) / src_w
        scale_y = float(img_height) / src_h
        ix0 = max(0, min(img_width, int(round(min(self.x0, self.x1) * scale_x))))
        iy0 = max(0, min(img_height, int(round(min(self.y0, self.y1) * scale_y))))
        ix1 = max(0, min(img_width, int(round(max(self.x0, self.x1) * scale_x))))
        iy1 = max(0, min(img_height, int(round(max(self.y0, self.y1) * scale_y))))
        return ix0, iy0, ix1, iy1


class ExtractedUnit(BaseModel):
    """Granular document unit matching extracted_units schema."""

    unit_id: UUID = Field(default_factory=uuid4)
    unit_type: UnitType = "text"
    heading_path: str | None = None
    content_text: str
    structured_json: dict[str, Any] | None = None
    bbox_json: BBox | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extractor: str


class ExtractedTable(BaseModel):
    """Atomic structured table matching structured_tables schema."""

    table_id: UUID = Field(default_factory=uuid4)
    table_title: str | None = None
    flattened_headers: list[str] = Field(default_factory=list)
    rows_json: list[list[str]] = Field(default_factory=list)
    markdown_text: str = ""
    detected_unit: str | None = None
    footnote_unit_ids: list[str] = Field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    integrity_status: str = "valid"
    bbox_json: BBox | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extractor: str = ""


class PageExtractionResult(BaseModel):
    """Normalized page extraction output returned by every extractor and cache."""

    physical_page_num: int = Field(ge=1)
    extractor: str
    extractor_version: str
    units: list[ExtractedUnit] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    mean_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    has_figure_or_chart: bool = False
    from_cache: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


_UNIT_CUE_RE = re.compile(
    r"\((USD|EUR|GBP|CAD|AUD|\$[KMB]?|%|units|pcs|kg|lbs|tons|hrs|days)\)"
    r"|\b(USD|EUR|GBP|CAD|AUD|in\s+thousands|in\s+millions|\$M|\$K)\b",
    re.IGNORECASE,
)


def detect_table_unit(*texts: str | None) -> str | None:
    """Detect common measurement or currency unit annotations in titles/headers."""
    combined = " ".join(t for t in texts if t)
    m = _UNIT_CUE_RE.search(combined)
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").strip() or None


def table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render headers and rows into a clean GitHub-flavored Markdown table."""
    col_count = max([len(headers), *(len(r) for r in rows)], default=0)
    if col_count == 0:
        return ""
    norm_headers = [
        (headers[i] if i < len(headers) else f"col_{i + 1}").replace("|", "\\|").replace("\n", " ").strip()
        for i in range(col_count)
    ]
    lines = [
        "| " + " | ".join(norm_headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in rows:
        cells = [
            (row[i] if i < len(row) else "").replace("|", "\\|").replace("\n", " ").strip()
            for i in range(col_count)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compute_config_fingerprint(config: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for an extractor configuration dictionary."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
