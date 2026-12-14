"""R03: 3-stage autonomous extraction router, parallel 300-DPI render/deskew, and hash cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import cv2
import numpy as np
import psycopg
import pymupdf
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.completeness import CompletenessReport, evaluate_page_completeness
from src.extraction.extractors.azure_layout import AzureLayoutExtractor, AzureQuotaOrOutageError
from src.extraction.extractors.base import BBox, ExtractedUnit, PageExtractionResult
from src.extraction.extractors.docling_ext import DoclingLocalExtractor, DoclingMode, MODE_FAST, MODE_TABLE
from src.extraction.extractors.pymupdf_ext import PyMuPDFExtractor
from src.extraction.extractors.vision_llm import VisionLLMExtractor, VisionLLMUnavailableError
from src.extraction.page_profiler import PageProfile, PageProfiler
from src.intake.malware_scanner import MalwareScanError, ScanReceipt
from src.telemetry import StageTimer, TelemetryLogger

logger = logging.getLogger(__name__)


class RoutedPageResult(BaseModel):
    """Final extraction outcome and completeness status for one physical page."""

    physical_page_num: int
    selected_tool: str
    escalated_to_vlm: bool = False
    status: str
    completeness: CompletenessReport
    extraction: PageExtractionResult


class DocumentExtractionResult(BaseModel):
    """Full document extraction summary across all 1..N pages."""

    source_id: UUID | None = None
    pages: list[RoutedPageResult] = Field(default_factory=list)


def _rotate_image_90_steps(img: np.ndarray, angle_cw: int) -> np.ndarray:
    norm = angle_cw % 360
    if norm == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if norm == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if norm == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def auto_deskew_png(
    png_bytes: bytes,
    *,
    hint_orientation: int = 0,
) -> tuple[bytes, int, int, float]:
    """Correct 90/180/270 orientation and fine skew (-12..+12 deg) on a rendered PNG."""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return png_bytes, 0, 0, 0.0

    # 1. If horizontal vs vertical projection suggests sideways text, rotate upright (0 vs 270/90).
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (gray < 220).astype(np.float32)
    if float(ink.mean()) > 0.002:
        row_var = float(np.var(ink.mean(axis=1)))
        col_var = float(np.var(ink.mean(axis=0)))
        if hint_orientation in {90, 270} or col_var > max(row_var * 1.4, 1e-6):
            cand_270 = _rotate_image_90_steps(img, 270)
            cand_90 = _rotate_image_90_steps(img, 90)
            # Pick rotation with maximum horizontal row-projection variance
            def _row_score(candidate: np.ndarray) -> float:
                g = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
                m = (g < 220).astype(np.float32)
                return float(np.var(m.mean(axis=1)))

            best_img = max((img, cand_90, cand_270), key=_row_score)
            img = best_img
        elif hint_orientation == 180:
            img = _rotate_image_90_steps(img, 180)

    # 2. Fine skew detection in [-10, +10] degrees on a downsampled thumbnail
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = min(1.0, 700.0 / max(1, max(h, w)))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1.0 else gray
    ink_small = (small < 220).astype(np.uint8)

    best_angle = 0.0
    best_score = -1.0
    sh, sw = ink_small.shape[:2]
    center_s = (sw / 2.0, sh / 2.0)

    # Coarse sweep (every 1.0 deg) then fine check around best
    if float(ink_small.mean()) > 0.002:
        for angle in np.arange(-10.0, 10.5, 1.0):
            M = cv2.getRotationMatrix2D(center_s, float(angle), 1.0)
            rot = cv2.warpAffine(ink_small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            score = float(np.var(rot.mean(axis=1)))
            if score > best_score:
                best_score = score
                best_angle = float(angle)

        if abs(best_angle) >= 0.8:
            # Fine sweep +/- 1.0 deg in 0.25 deg increments
            for angle in np.arange(best_angle - 1.0, best_angle + 1.1, 0.25):
                M = cv2.getRotationMatrix2D(center_s, float(angle), 1.0)
                rot = cv2.warpAffine(ink_small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
                score = float(np.var(rot.mean(axis=1)))
                if score > best_score:
                    best_score = score
                    best_angle = float(angle)

    if abs(best_angle) >= 0.6:
        M_full = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_angle, 1.0)
        img = cv2.warpAffine(
            img,
            M_full,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    ok, encoded = cv2.imencode(".png", img)
    out_bytes = encoded.tobytes() if ok else png_bytes
    out_h, out_w = img.shape[:2]
    return out_bytes, out_w, out_h, round(best_angle, 2)


def _render_single_page_worker(args: tuple[bytes, int, int, int]) -> tuple[int, bytes, int, int, float]:
    pdf_bytes, page_num, dpi, orientation = args
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc.load_page(page_num - 1)
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        raw_png = pix.tobytes("png")
    finally:
        doc.close()
    deskewed_png, img_w, img_h, skew_deg = auto_deskew_png(raw_png, hint_orientation=orientation)
    return page_num, deskewed_png, img_w, img_h, skew_deg


def _bbox_overlap_ratio(inner: BBox, outer: BBox, img_w: int, img_h: int) -> float:
    ax0, ay0, ax1, ay1 = inner.to_image_px(img_w, img_h)
    bx0, by0, bx1, by1 = outer.to_image_px(img_w, img_h)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_inner = max(1.0, float((ax1 - ax0) * (ay1 - ay0)))
    return inter / area_inner


class ExtractionCache:
    """Disk cache keyed by extractor-specific input hash + extractor config fingerprint."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def pdf_page_input_hash(pdf_sha256: str, physical_page_num: int) -> str:
        """Input hash for vector PDF extractors (PyMuPDF): PDF SHA-256 + page number."""
        return hashlib.sha256(f"{pdf_sha256}:page:{physical_page_num}".encode("utf-8")).hexdigest()

    @staticmethod
    def png_input_hash(png_bytes: bytes) -> str:
        """Input hash for visual extractors (Azure Layout, Docling, Vision LLM): rendered PNG SHA-256."""
        return hashlib.sha256(png_bytes).hexdigest()

    @staticmethod
    def key_for(input_hash: str, extractor_name: str, config_fingerprint: str) -> str:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", extractor_name)
        safe_cfg = re.sub(r"[^A-Za-z0-9._-]+", "_", config_fingerprint)[:16]
        return f"{safe_name}_{input_hash}_{safe_cfg}"

    def get(
        self,
        input_hash: str,
        extractor_name: str,
        config_fingerprint: str,
        physical_page_num: int,
    ) -> PageExtractionResult | None:
        path = self.cache_dir / f"{self.key_for(input_hash, extractor_name, config_fingerprint)}.json"
        if not path.exists():
            return None
        try:
            loaded = PageExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
            fresh_units = [u.model_copy(update={"unit_id": uuid4()}) for u in loaded.units]
            fresh_tables = [t.model_copy(update={"table_id": uuid4()}) for t in loaded.tables]
            return loaded.model_copy(
                update={
                    "physical_page_num": physical_page_num,
                    "units": fresh_units,
                    "tables": fresh_tables,
                    "from_cache": True,
                }
            )
        except Exception:
            return None

    def put(
        self,
        input_hash: str,
        extractor_name: str,
        config_fingerprint: str,
        result: PageExtractionResult,
    ) -> None:
        path = self.cache_dir / f"{self.key_for(input_hash, extractor_name, config_fingerprint)}.json"
        path.write_text(result.model_dump_json(), encoding="utf-8")


class ExtractionRouter:
    """Orchestrates Stage 1 profiling, Stage 2 primary routing + caching, and Stage 3 completeness + VLM escalation."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        *,
        pymupdf_extractor: PyMuPDFExtractor | None = None,
        azure_extractor: AzureLayoutExtractor | None = None,
        docling_extractor: DoclingLocalExtractor | None = None,
        vision_extractor: VisionLLMExtractor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.telemetry = telemetry
        self.cache = ExtractionCache(self.settings.extraction_cache_dir)

        self.pymupdf_ext = pymupdf_extractor or PyMuPDFExtractor(telemetry=self.telemetry)
        self.azure_ext = azure_extractor or AzureLayoutExtractor(settings=self.settings, telemetry=self.telemetry)
        self.docling_ext = docling_extractor or DoclingLocalExtractor(settings=self.settings, telemetry=self.telemetry)
        self.vision_ext = vision_extractor or VisionLLMExtractor(settings=self.settings, telemetry=self.telemetry)

    def extract_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        scan_receipt: ScanReceipt | None = None,
        source_id: UUID | None = None,
        conn: psycopg.Connection | None = None,
        profiles: list[PageProfile] | None = None,
    ) -> DocumentExtractionResult:
        """Execute the 3-stage extraction pipeline across all 1..N physical pages."""
        if scan_receipt is not None and scan_receipt.verdict != "CLEAN":
            raise MalwareScanError(
                f"Refusing extraction; ClamAV verdict is {scan_receipt.verdict}"
            )
        if conn is not None and self.telemetry is not None and self.telemetry._conn is None:
            self.telemetry.bind_connection(conn)

        # Stage 1: Read profiles from DB or profile now
        page_profiles = self._resolve_profiles(
            pdf_bytes,
            profiles=profiles,
            source_id=source_id,
            conn=conn,
        )

        # Parallel 300-DPI render + auto-deskew for all pages (needed for completeness ink check + OCR)
        render_jobs = [
            (pdf_bytes, p.physical_page_num, self.settings.render_dpi, p.orientation_angle)
            for p in page_profiles
        ]
        rendered: dict[int, tuple[bytes, int, int, float]] = {}
        max_workers = min(max(1, len(render_jobs)), min(4, os.cpu_count() or 2))
        if len(render_jobs) <= 1 or max_workers == 1:
            for job in render_jobs:
                pnum, png_b, w, h, skew = _render_single_page_worker(job)
                rendered[pnum] = (png_b, w, h, skew)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for pnum, png_b, w, h, skew in pool.map(_render_single_page_worker, render_jobs):
                    rendered[pnum] = (png_b, w, h, skew)

        pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        routed_pages: list[RoutedPageResult] = []
        try:
            for profile in page_profiles:
                pnum = profile.physical_page_num
                png_bytes, img_w, img_h, _ = rendered[pnum]
                page_obj = doc.load_page(pnum - 1)

                routed = self._process_single_page(
                    page_obj=page_obj,
                    profile=profile,
                    pdf_sha256=pdf_sha256,
                    png_bytes=png_bytes,
                    img_w=img_w,
                    img_h=img_h,
                    source_id=source_id,
                )
                routed_pages.append(routed)

                if conn is not None and source_id is not None:
                    self._persist_page_result(conn, source_id, routed)
        finally:
            doc.close()

        if conn is not None and source_id is not None:
            overall = (
                "needs_review"
                if any(p.status in {"failed", "needs_review"} for p in routed_pages)
                else "extracted"
            )
            conn.execute(
                "UPDATE sources SET status = %s WHERE source_id = %s",
                (overall, str(source_id)),
            )

        return DocumentExtractionResult(source_id=source_id, pages=routed_pages)

    def _resolve_profiles(
        self,
        pdf_bytes: bytes,
        *,
        profiles: list[PageProfile] | None,
        source_id: UUID | None,
        conn: psycopg.Connection | None,
    ) -> list[PageProfile]:
        if profiles is not None:
            return profiles
        if conn is not None and source_id is not None:
            rows = conn.execute(
                """
                SELECT physical_page_num, page_type, native_text_chars,
                       vector_drawing_count, embedded_image_area_ratio,
                       text_column_count, orientation_angle, mixed_native_image,
                       has_table_signals, status
                FROM page_manifest
                WHERE source_id = %s
                ORDER BY physical_page_num
                """,
                (str(source_id),),
            ).fetchall()
            if rows:
                return [PageProfile.model_validate(r) for r in rows]
        profiler = PageProfiler(settings=self.settings, telemetry=self.telemetry)
        return profiler.profile_pdf_bytes(pdf_bytes, source_id=source_id, conn=conn).pages

    def _process_single_page(
        self,
        *,
        page_obj: pymupdf.Page,
        profile: PageProfile,
        pdf_sha256: str,
        png_bytes: bytes,
        img_w: int,
        img_h: int,
        source_id: UUID | None,
    ) -> RoutedPageResult:
        pnum = profile.physical_page_num
        png_hash = self.cache.png_input_hash(png_bytes)

        # Stage 2: Primary route
        primary_result = self._run_stage2_primary(
            page_obj=page_obj,
            profile=profile,
            pdf_sha256=pdf_sha256,
            png_bytes=png_bytes,
            png_hash=png_hash,
            img_w=img_w,
            img_h=img_h,
            source_id=source_id,
        )

        # Stage 3: Completeness evaluation (always runs freshly, outside cache)
        report = evaluate_page_completeness(primary_result, png_bytes, self.settings, profile=profile)
        if not report.needs_escalation:
            return RoutedPageResult(
                physical_page_num=pnum,
                selected_tool=primary_result.extractor,
                escalated_to_vlm=False,
                status="completed",
                completeness=report,
                extraction=primary_result,
            )

        active_result = primary_result
        active_report = report
        tool_chain = primary_result.extractor

        # If Stage 2 used docling_fast and completeness flagged uncovered ink or low confidence,
        # escalate to docling_table before invoking Vision LLM.
        if MODE_FAST in primary_result.extractor:
            if profile.page_type == "hybrid" or profile.mixed_native_image:
                table_result = self._extract_hybrid_page(
                    page_obj=page_obj,
                    pdf_sha256=pdf_sha256,
                    physical_page_num=pnum,
                    png_bytes=png_bytes,
                    png_hash=png_hash,
                    img_w=img_w,
                    img_h=img_h,
                    source_id=source_id,
                    has_table_signals=True,
                    allow_azure=False,
                )
            else:
                table_result = self._extract_docling_cached(
                    png_bytes=png_bytes,
                    png_hash=png_hash,
                    physical_page_num=pnum,
                    source_id=source_id,
                    mode=MODE_TABLE,
                )
            table_report = evaluate_page_completeness(table_result, png_bytes, self.settings, profile=profile)
            tool_chain = f"{primary_result.extractor}->{MODE_TABLE}"
            if not table_report.needs_escalation:
                return RoutedPageResult(
                    physical_page_num=pnum,
                    selected_tool=tool_chain,
                    escalated_to_vlm=False,
                    status="completed",
                    completeness=table_report,
                    extraction=table_result,
                )
            active_result = table_result
            active_report = table_report

        # Escalate to Vision LLM (cache keyed by rendered PNG SHA-256 + model/prompt/schema fingerprint)
        vlm_fp = self.vision_ext.cache_fingerprint()
        cached_vlm = self.cache.get(png_hash, "vision_llm", vlm_fp, pnum)
        vlm_result: PageExtractionResult | None = cached_vlm
        vlm_error: str | None = None

        if vlm_result is None:
            try:
                vlm_result = self.vision_ext.extract_page_png(
                    png_bytes,
                    physical_page_num=pnum,
                    img_width=img_w,
                    img_height=img_h,
                    source_id=source_id,
                )
                self.cache.put(png_hash, "vision_llm", vlm_fp, vlm_result)
            except VisionLLMUnavailableError as exc:
                vlm_error = str(exc)
                logger.warning(
                    "Vision LLM escalation unavailable for source=%s page=%s: %s",
                    source_id,
                    pnum,
                    vlm_error,
                )

        if vlm_result is not None:
            vlm_report = evaluate_page_completeness(vlm_result, png_bytes, self.settings, profile=profile)
            status = "escalated" if vlm_report.passed else "partially_completed"
            return RoutedPageResult(
                physical_page_num=pnum,
                selected_tool=f"{tool_chain}->vision_llm",
                escalated_to_vlm=True,
                status=status,
                completeness=vlm_report,
                extraction=vlm_result,
            )

        # Zero silent drops: if VLM unavailable, record explicit partial/needs_review/failed status
        has_any_content = active_report.extracted_chars > 0 or len(active_result.tables) > 0
        fallback_status = "needs_review" if has_any_content else "failed"
        if vlm_error:
            active_result.raw_metadata["vlm_escalation_error"] = vlm_error
        return RoutedPageResult(
            physical_page_num=pnum,
            selected_tool=tool_chain,
            escalated_to_vlm=True,
            status=fallback_status,
            completeness=active_report,
            extraction=active_result,
        )

    def _run_stage2_primary(
        self,
        *,
        page_obj: pymupdf.Page,
        profile: PageProfile,
        pdf_sha256: str,
        png_bytes: bytes,
        png_hash: str,
        img_w: int,
        img_h: int,
        source_id: UUID | None,
    ) -> PageExtractionResult:
        pnum = profile.physical_page_num
        is_clean_upright_digital = (
            profile.page_type == "digital"
            and profile.orientation_angle == 0
            and profile.vector_drawing_count < self.settings.grid_table_min_drawings
            and not profile.mixed_native_image
        )

        if is_clean_upright_digital:
            return self._extract_pymupdf_cached(
                page_obj=page_obj,
                pdf_sha256=pdf_sha256,
                physical_page_num=pnum,
                source_id=source_id,
            )

        if profile.page_type == "hybrid" or profile.mixed_native_image:
            return self._extract_hybrid_page(
                page_obj=page_obj,
                pdf_sha256=pdf_sha256,
                physical_page_num=pnum,
                png_bytes=png_bytes,
                png_hash=png_hash,
                img_w=img_w,
                img_h=img_h,
                source_id=source_id,
                has_table_signals=profile.has_table_signals,
            )

        # Scanned, vector_outlined, rotated, or high-grid tabular page -> Azure Layout or Docling fallback
        return self._extract_layout_with_fallback(
            physical_page_num=pnum,
            png_bytes=png_bytes,
            png_hash=png_hash,
            img_w=img_w,
            img_h=img_h,
            source_id=source_id,
            has_table_signals=profile.has_table_signals,
        )

    def _extract_pymupdf_cached(
        self,
        *,
        page_obj: pymupdf.Page,
        pdf_sha256: str,
        physical_page_num: int,
        source_id: UUID | None,
    ) -> PageExtractionResult:
        """Cache PyMuPDF by PDF SHA-256 + page_num + config fingerprint (independent of render DPI)."""
        input_hash = self.cache.pdf_page_input_hash(pdf_sha256, physical_page_num)
        fp = self.pymupdf_ext.cache_fingerprint()
        cached = self.cache.get(input_hash, "pymupdf", fp, physical_page_num)
        if cached is not None:
            return cached
        res = self.pymupdf_ext.extract_page(page_obj, physical_page_num=physical_page_num, source_id=source_id)
        self.cache.put(input_hash, "pymupdf", fp, res)
        return res

    def _extract_docling_cached(
        self,
        *,
        png_bytes: bytes,
        png_hash: str,
        physical_page_num: int,
        source_id: UUID | None,
        mode: DoclingMode,
    ) -> PageExtractionResult:
        doc_fp = self.docling_ext.cache_fingerprint(mode=mode)
        cached_doc = self.cache.get(png_hash, mode, doc_fp, physical_page_num)
        if cached_doc is not None:
            return cached_doc
        res = self.docling_ext.extract_page_png(
            png_bytes,
            physical_page_num=physical_page_num,
            source_id=source_id,
            mode=mode,
        )
        self.cache.put(png_hash, mode, doc_fp, res)
        return res

    def _extract_layout_with_fallback(
        self,
        *,
        physical_page_num: int,
        png_bytes: bytes,
        png_hash: str,
        img_w: int,
        img_h: int,
        source_id: UUID | None,
        has_table_signals: bool = False,
        allow_azure: bool = True,
    ) -> PageExtractionResult:
        if allow_azure and self.azure_ext.is_configured():
            az_fp = self.azure_ext.cache_fingerprint()
            cached_az = self.cache.get(png_hash, "azure_layout", az_fp, physical_page_num)
            if cached_az is not None:
                return cached_az
            try:
                res = self.azure_ext.extract_page_png(
                    png_bytes,
                    physical_page_num=physical_page_num,
                    img_width=img_w,
                    img_height=img_h,
                    source_id=source_id,
                )
                self.cache.put(png_hash, "azure_layout", az_fp, res)
                return res
            except AzureQuotaOrOutageError:
                pass

        mode: DoclingMode = MODE_TABLE if has_table_signals else MODE_FAST
        return self._extract_docling_cached(
            png_bytes=png_bytes,
            png_hash=png_hash,
            physical_page_num=physical_page_num,
            source_id=source_id,
            mode=mode,
        )

    def _extract_hybrid_page(
        self,
        *,
        page_obj: pymupdf.Page,
        pdf_sha256: str,
        physical_page_num: int,
        png_bytes: bytes,
        png_hash: str,
        img_w: int,
        img_h: int,
        source_id: UUID | None,
        has_table_signals: bool = False,
        allow_azure: bool = True,
    ) -> PageExtractionResult:
        """Extract native PyMuPDF content AND OCR embedded image regions for hybrid pages."""
        native_res = self._extract_pymupdf_cached(
            page_obj=page_obj,
            pdf_sha256=pdf_sha256,
            physical_page_num=physical_page_num,
            source_id=source_id,
        )
        ocr_res = self._extract_layout_with_fallback(
            physical_page_num=physical_page_num,
            png_bytes=png_bytes,
            png_hash=png_hash,
            img_w=img_w,
            img_h=img_h,
            source_id=source_id,
            has_table_signals=has_table_signals,
            allow_azure=allow_azure,
        )

        # Keep crisp native units (excluding '[Embedded image region]' placeholders) + non-overlapping OCR units
        figure_boxes = [
            u.bbox_json
            for u in native_res.units
            if u.unit_type == "figure" and u.bbox_json is not None
        ]
        native_text_boxes = [
            u.bbox_json
            for u in native_res.units
            if u.unit_type != "figure" and u.bbox_json is not None
        ] + [t.bbox_json for t in native_res.tables if t.bbox_json is not None]

        merged_units: list[ExtractedUnit] = [
            u for u in native_res.units if u.unit_type != "figure"
        ]
        for ocr_u in ocr_res.units:
            if ocr_u.bbox_json is None:
                continue
            overlaps_native = any(
                _bbox_overlap_ratio(ocr_u.bbox_json, nb, img_w, img_h) > 0.35
                for nb in native_text_boxes
            )
            if overlaps_native:
                continue
            # Prefer OCR text/chart inside embedded image regions or outside native text
            inside_fig = any(
                _bbox_overlap_ratio(ocr_u.bbox_json, fb, img_w, img_h) > 0.25
                for fb in figure_boxes
            )
            if inside_fig or not native_text_boxes:
                merged_units.append(ocr_u)

        merged_tables = list(native_res.tables)
        for ocr_t in ocr_res.tables:
            if ocr_t.bbox_json is None:
                merged_tables.append(ocr_t)
                continue
            overlaps_native_tbl = any(
                _bbox_overlap_ratio(ocr_t.bbox_json, nt.bbox_json, img_w, img_h) > 0.35
                for nt in native_res.tables
                if nt.bbox_json is not None
            )
            if not overlaps_native_tbl:
                merged_tables.append(ocr_t)

        confs = [u.confidence for u in merged_units] + [t.confidence for t in merged_tables]
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        has_fig = any(u.unit_type in {"figure", "chart"} for u in merged_units)

        return PageExtractionResult(
            physical_page_num=physical_page_num,
            extractor=f"pymupdf+{ocr_res.extractor}",
            extractor_version=f"{native_res.extractor_version}+{ocr_res.extractor_version}",
            units=merged_units,
            tables=merged_tables,
            mean_confidence=round(mean_conf, 4),
            has_figure_or_chart=has_fig,
            from_cache=ocr_res.from_cache,
        )

    @staticmethod
    def _persist_page_result(
        conn: psycopg.Connection,
        source_id: UUID,
        routed: RoutedPageResult,
    ) -> None:
        pnum = routed.physical_page_num
        conn.execute(
            "DELETE FROM extracted_units WHERE source_id = %s AND physical_page_num = %s",
            (str(source_id), pnum),
        )
        conn.execute(
            "DELETE FROM structured_tables WHERE source_id = %s AND physical_page_num = %s",
            (str(source_id), pnum),
        )

        for unit in routed.extraction.units:
            conn.execute(
                """
                INSERT INTO extracted_units (
                    unit_id, source_id, physical_page_num, unit_type,
                    heading_path, content_text, structured_json, bbox_json,
                    confidence, extractor
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)
                """,
                (
                    str(unit.unit_id),
                    str(source_id),
                    pnum,
                    unit.unit_type,
                    unit.heading_path,
                    unit.content_text,
                    json.dumps(unit.structured_json) if unit.structured_json is not None else None,
                    unit.bbox_json.model_dump_json() if unit.bbox_json else None,
                    unit.confidence,
                    unit.extractor,
                ),
            )

        for tbl in routed.extraction.tables:
            conn.execute(
                """
                INSERT INTO structured_tables (
                    table_id, source_id, physical_page_num, table_title,
                    flattened_headers, rows_json, markdown_text, detected_unit,
                    footnote_unit_ids, row_count, col_count, integrity_status
                )
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    str(tbl.table_id),
                    str(source_id),
                    pnum,
                    tbl.table_title,
                    json.dumps(tbl.flattened_headers),
                    json.dumps(tbl.rows_json),
                    tbl.markdown_text,
                    tbl.detected_unit,
                    json.dumps(tbl.footnote_unit_ids),
                    tbl.row_count,
                    tbl.col_count,
                    tbl.integrity_status,
                ),
            )

        conn.execute(
            """
            UPDATE page_manifest
            SET selected_tool = %s,
                escalated_to_vlm = %s,
                ink_coverage_ratio = %s,
                extracted_bbox_coverage = %s,
                confidence = %s,
                status = %s
            WHERE source_id = %s AND physical_page_num = %s
            """,
            (
                routed.selected_tool,
                routed.escalated_to_vlm,
                routed.completeness.ink_coverage_ratio,
                routed.completeness.extracted_bbox_coverage,
                routed.completeness.mean_confidence,
                routed.status,
                str(source_id),
                pnum,
            ),
        )
