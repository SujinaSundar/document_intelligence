"""Epic 4 tests: bounded parallel OCR workers, lazy/skip-skew optimization, region-cropped VLM, and shared RPM rate limiter."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pymupdf

from src.config import Settings
from src.db.connection import apply_schema, close_pools, get_connection
from src.extraction.completeness import CompletenessReport
from src.extraction.extractors.base import BBox, ExtractedUnit, PageExtractionResult
from src.extraction.extractors.docling_ext import DoclingLocalExtractor
from src.extraction.extractors.vision_llm import VisionLLMExtractor, _SharedRateLimiter
from src.extraction.page_profiler import CanonicalRegion, PageProfile
from src.extraction.router import ExtractionRouter, auto_deskew_png
from src.telemetry import TelemetryLogger


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    params: dict[str, object] = {
        "local_only": True,
        "ollama_base_url": "http://127.0.0.1:39994",
        "data_dir": tmp_path,
        "raw_attachments_dir": tmp_path / "raw",
        "quarantine_dir": tmp_path / "quarantine",
        "extraction_cache_dir": tmp_path / "cache",
        "job_spool_dir": tmp_path / "spool",
        "enable_embedded_worker": False,
        "enable_region_cropped_vlm": True,
        "extraction_ocr_workers": 2,
    }
    params.update(overrides)
    cfg = Settings(**params)  # type: ignore[arg-type]
    cfg.ensure_directories()
    return cfg


def test_epic4_shared_vlm_rate_limiter_spaces_concurrent_calls() -> None:
    limiter = _SharedRateLimiter()
    t0 = time.perf_counter()

    def _call(_idx: int) -> float:
        sem = limiter.get_semaphore("gemini", max_concurrency=2)
        with sem:
            limiter.wait_slot("gemini", rpm_limit=120)  # 0.5s min interval
            return time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=3) as pool:
        timestamps = sorted(pool.map(_call, range(3)))

    elapsed = timestamps[-1] - timestamps[0]
    assert elapsed >= 0.85, f"Expected spaced timestamps >= 0.85s, got {timestamps}"


def test_epic4_region_cropped_vlm_escalation_and_bbox_remapping(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)

    # Render a clean 1-page image-based PDF with text near top AND a distinct lower graphic strip box
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 90), "Quarterly Financial Review Summary for Operational Governance.", fontsize=13)
    page.insert_text((72, 120), "Operating surplus remains on track for FY2025 commitments.", fontsize=13)
    # Uncovered lower figure/text block inside [100..450, 560..630] pt -> < 20% of page area
    page.draw_rect(pymupdf.Rect(100, 560, 450, 630), color=(0.1, 0.1, 0.1), width=2.0)
    page.insert_text((115, 600), "Special Note: CapEx reserve GBP 42m.", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    # Fake Vision extractor recording cropped vs full image pixel dimensions
    seen_dims: list[tuple[int, int]] = []

    class _FakeRegionVision(VisionLLMExtractor):
        def extract_page_png(
            self,
            png_bytes: bytes,
            *,
            physical_page_num: int,
            img_width: int,
            img_height: int,
            source_id: Any = None,
        ) -> PageExtractionResult:
            seen_dims.append((img_width, img_height))
            return PageExtractionResult(
                physical_page_num=physical_page_num,
                extractor="vision_llm",
                extractor_version="fake-crop-v1",
                units=[
                    ExtractedUnit(
                        unit_type="text",
                        content_text="Special Note: CapEx reserve GBP 42m.",
                        bbox_json=BBox(
                            x0=10.0,
                            y0=10.0,
                            x1=float(max(20, img_width - 10)),
                            y1=float(max(20, img_height - 10)),
                            coord_space="image_px",
                            width=float(img_width),
                            height=float(img_height),
                        ),
                        confidence=0.96,
                        extractor="vision_llm",
                    )
                ],
                tables=[],
                mean_confidence=0.96,
            )

    class _FakeDocling(DoclingLocalExtractor):
        def extract_page_png(
            self,
            png_bytes: bytes,
            *,
            physical_page_num: int,
            source_id: Any = None,
            mode: Any = "docling_fast",
        ) -> PageExtractionResult:
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            return PageExtractionResult(
                physical_page_num=physical_page_num,
                extractor=str(mode),
                extractor_version="fake-docling",
                units=[
                    ExtractedUnit(
                        unit_type="text",
                        content_text="Quarterly Financial Review Summary Operating surplus FY2025.",
                        bbox_json=BBox(
                            x0=0.10 * w,
                            y0=0.09 * h,
                            x1=0.85 * w,
                            y1=0.18 * h,
                            coord_space="image_px",
                            width=float(w),
                            height=float(h),
                        ),
                        confidence=0.96,
                        extractor=str(mode),
                    ),
                    ExtractedUnit(
                        unit_type="chart",
                        content_text="[chart region]",
                        bbox_json=BBox(
                            x0=0.15 * w,
                            y0=0.69 * h,
                            x1=0.75 * w,
                            y1=0.81 * h,
                            coord_space="image_px",
                            width=float(w),
                            height=float(h),
                        ),
                        confidence=0.95,
                        extractor=str(mode),
                    ),
                ],
                tables=[],
                mean_confidence=0.955,
                has_figure_or_chart=True,
            )

    router = ExtractionRouter(
        settings=cfg,
        docling_extractor=_FakeDocling(settings=cfg),
        vision_extractor=_FakeRegionVision(settings=cfg),
    )

    # Render image dimensions at 300 DPI for exact page size check
    full_w = int(round(612 * cfg.render_dpi / 72.0))
    full_h = int(round(792 * cfg.render_dpi / 72.0))
    profile = PageProfile(
        physical_page_num=1,
        page_type="scanned",
        native_text_chars=0,
        vector_drawing_count=2,
        embedded_image_area_ratio=0.1,
        text_column_count=1,
        orientation_angle=0,
        mixed_native_image=False,
        has_table_signals=False,
        canonical_objects=[
            CanonicalRegion(
                region_id="r1",
                region_type="chart_or_figure",
                bbox_norm=[0.15, 0.69, 0.75, 0.81],
                recommended_parser="vision_llm",
            )
        ],
    )
    res = router.extract_pdf_bytes(pdf_bytes, profiles=[profile])
    assert len(res.pages) == 1
    p1 = res.pages[0]
    assert p1.escalated_to_vlm is True
    assert p1.selected_tool.endswith("->vision_llm_crop")
    assert p1.status == "escalated"
    assert len(seen_dims) == 1
    crop_w, crop_h = seen_dims[0]
    assert crop_w * crop_h < 0.45 * full_w * full_h
    assert any("CapEx reserve GBP 42m" in u.content_text for u in p1.extraction.units)
    # Remapped coordinates live in lower half of full page
    capex_unit = next(u for u in p1.extraction.units if "CapEx reserve" in u.content_text)
    assert capex_unit.bbox_json is not None
    assert capex_unit.bbox_json.y0 > 0.60 * full_h


def test_epic4_parallel_ocr_pool_and_telemetry_thread_safety(tmp_path: Path) -> None:
    # Build 4 scanned pages with crisp OCRable text (passes locally via RapidOCR without VLM)
    doc = pymupdf.open()
    for idx in range(4):
        src_doc = pymupdf.open()
        sp = src_doc.new_page(width=612, height=792)
        for line_i in range(4):
            sp.insert_text(
                (72, 100 + line_i * 36),
                f"Document section {idx + 1} line {line_i + 1}: total operating budget is GBP {150 + idx * 25} million.",
                fontsize=14,
            )
        pix = sp.get_pixmap(dpi=150)
        p = doc.new_page(width=612, height=792)
        p.insert_image(p.rect, pixmap=pix)
        src_doc.close()
    pdf_bytes = doc.tobytes()
    doc.close()

    # Check skip_fine_skew optimization works identically for digital/vector pages
    _, _, _, skew = auto_deskew_png(pix.tobytes("png"), skip_fine_skew=True)
    assert skew == 0.0

    cfg_seq = _make_settings(tmp_path / "seq", extraction_ocr_workers=1)
    cfg_par = _make_settings(tmp_path / "par", extraction_ocr_workers=2)

    tel_seq = TelemetryLogger()
    tel_par = TelemetryLogger()
    r_seq = ExtractionRouter(settings=cfg_seq, telemetry=tel_seq)
    r_par = ExtractionRouter(settings=cfg_par, telemetry=tel_par)

    res_seq = r_seq.extract_pdf_bytes(pdf_bytes)
    res_par = r_par.extract_pdf_bytes(pdf_bytes)

    assert [p.physical_page_num for p in res_seq.pages] == [1, 2, 3, 4]
    assert [p.physical_page_num for p in res_par.pages] == [1, 2, 3, 4]
    assert len(tel_par.events) == len(tel_seq.events) >= 4
    seq_chars = sum(p.completeness.extracted_chars for p in res_seq.pages)
    par_chars = sum(p.completeness.extracted_chars for p in res_par.pages)
    assert par_chars == seq_chars > 200
