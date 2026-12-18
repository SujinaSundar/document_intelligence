"""R03: 3-stage autonomous extraction router, parallel 300-DPI render/deskew, and hash cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from uuid import UUID, uuid4

import cv2
import numpy as np
import psycopg
import pymupdf
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.extraction.completeness import (
    CompletenessReport,
    evaluate_page_completeness,
    find_ocr_misreads,
    find_total_mismatches,
    fix_ocr_misreads,
)
from src.extraction.extractors.azure_layout import AzureLayoutExtractor, AzureQuotaOrOutageError
from src.extraction.extractors.base import BBox, ExtractedTable, ExtractedUnit, PageExtractionResult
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


def fix_result_ocr_misreads(result: PageExtractionResult) -> PageExtractionResult:
    """Copy of an OCR result with unambiguous digit/letter confusions fixed in units and tables (the cached
    result is left as OCR produced it). raw_metadata.ocr_misreads_fixed counts the fixes."""
    before = len(find_ocr_misreads(result.units, result.tables))
    if not before:
        return result
    units = [u.model_copy(update={"content_text": fix_ocr_misreads(u.content_text)}) for u in result.units]
    tables = [
        t.model_copy(update={
            "table_title": fix_ocr_misreads(t.table_title) if t.table_title else t.table_title,
            "flattened_headers": [fix_ocr_misreads(h) for h in t.flattened_headers],
            "rows_json": [[fix_ocr_misreads(c) for c in row] for row in t.rows_json],
            "markdown_text": fix_ocr_misreads(t.markdown_text),
        })
        for t in result.tables
    ]
    fixed = before - len(find_ocr_misreads(units, tables))
    meta = {**result.raw_metadata, "ocr_misreads_fixed": fixed}
    return result.model_copy(update={"units": units, "tables": tables, "raw_metadata": meta})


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
    skip_fine_skew: bool = False,
) -> tuple[bytes, int, int, float]:
    """Correct 90/180/270 orientation and fine skew (-12..+12 deg) on a rendered PNG."""
    if skip_fine_skew and hint_orientation == 0 and len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        import struct

        w_hdr, h_hdr = struct.unpack(">II", png_bytes[16:24])
        return png_bytes, int(w_hdr), int(h_hdr), 0.0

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

    # Coarse sweep (every 1.0 deg) then fine check around best (skipped for crisp digital/vector pages)
    if not skip_fine_skew and float(ink_small.mean()) > 0.002:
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


def _render_single_page_worker(
    args: tuple[bytes, int, int, int] | tuple[bytes, int, int, int, bool],
) -> tuple[int, bytes, int, int, float]:
    pdf_bytes, page_num, dpi, orientation = args[:4]
    skip_fine = bool(args[4]) if len(args) > 4 else False
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc.load_page(page_num - 1)
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        raw_png = pix.tobytes("png")
    finally:
        doc.close()
    deskewed_png, img_w, img_h, skew_deg = auto_deskew_png(
        raw_png,
        hint_orientation=orientation,
        skip_fine_skew=skip_fine,
    )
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


def _transposed_box(b: BBox) -> BBox:
    """The same box with its x and y read the other way round (in the box's own coordinate space)."""
    sw, sh = (1000.0, 1000.0) if b.coord_space == "norm_1000" else (b.width or 1000.0, b.height or 1000.0)
    return b.model_copy(update={"x0": b.y0 / sh * sw, "y0": b.x0 / sw * sh, "x1": b.y1 / sh * sw, "y1": b.x1 / sw * sh})


def align_vision_boxes_to_ocr(
    vlm: PageExtractionResult, ocr: PageExtractionResult, img_w: int, img_h: int
) -> PageExtractionResult:
    """Copy of a vision read whose unit and table boxes are each set the right way round, checked against the OCR
    read of the same page. Gemini is asked for y-first boxes and the reply is converted, but within one reply it
    sometimes writes some boxes x-first and others y-first, so no single per-reply decision fits every box. A box is
    turned only when the OCR lines carrying its own words lie clearly inside the turned box and not the stored one."""
    ocr_lines = []
    for u in ocr.units:
        words = re.findall(r"\w+", u.content_text.lower())
        if u.bbox_json is not None and u.confidence >= 0.8 and len(words) >= 2:
            ocr_lines.append((set(words), u.bbox_json))
    if not ocr_lines:
        return vlm

    def table_text(t: ExtractedTable) -> str:
        return " ".join([t.table_title or "", *t.flattened_headers, *(c for row in t.rows_json for c in row)])

    item_words = [set(re.findall(r"\w+", x.lower())) for x in
                  [*(u.content_text for u in vlm.units), *(table_text(t) for t in vlm.tables)]]

    def aligned(box: BBox | None, idx: int, min_lines: int) -> BBox | None:
        if box is None:
            return None
        words = item_words[idx]
        # only OCR lines that belong to this item and no other: a row label repeated in a neighbouring table would
        # otherwise pull the box towards that table
        own = [b for w, b in ocr_lines if len(w & words) >= 0.8 * len(w)
               and not any(len(w & other) >= 0.8 * len(w) for j, other in enumerate(item_words) if j != idx)]
        if len(own) < min_lines:
            return None
        turned = _transposed_box(box)
        inside = sum(_bbox_overlap_ratio(b, box, img_w, img_h) for b in own) / len(own)
        inside_turned = sum(_bbox_overlap_ratio(b, turned, img_w, img_h) for b in own) / len(own)
        return turned if inside_turned >= 0.5 and inside_turned > inside + 0.3 else None

    units, tables, turned = [], [], 0
    for i, u in enumerate(vlm.units):
        nb = aligned(u.bbox_json, i, 1)
        turned += nb is not None
        units.append(u.model_copy(update={"bbox_json": nb}) if nb is not None else u)
    for i, t in enumerate(vlm.tables):
        nb = aligned(t.bbox_json, len(vlm.units) + i, 2)  # a table's words are common: want two of its own OCR lines
        turned += nb is not None
        tables.append(t.model_copy(update={"bbox_json": nb}) if nb is not None else t)
    if not turned:
        return vlm
    meta = {**vlm.raw_metadata, "boxes_turned_to_match_ocr": turned}
    return vlm.model_copy(update={"units": units, "tables": tables, "raw_metadata": meta})


def fill_vision_gaps_from_ocr(
    vlm: PageExtractionResult, ocr: PageExtractionResult, img_w: int, img_h: int
) -> PageExtractionResult:
    """Copy of a vision read plus the OCR text lines lying where the vision read has no unit or table: a vision
    model can skip whole graphics (a donut, a treemap), and printed text must not be lost because of it."""
    covered = [b for b in [*(u.bbox_json for u in vlm.units), *(t.bbox_json for t in vlm.tables)] if b is not None]
    vlm_tokens = re.findall(r"\w+", " ".join(
        [u.content_text for u in vlm.units]
        + [" ".join([t.table_title or "", *t.flattened_headers, *(c for row in t.rows_json for c in row)]) for t in vlm.tables]
    ).lower())
    vlm_words = set(vlm_tokens)
    vlm_pairs = set(zip(vlm_tokens, vlm_tokens[1:]))

    def is_gap(u: ExtractedUnit) -> bool:
        words = re.findall(r"\w+", u.content_text.lower())
        return bool(
            u.bbox_json is not None
            and u.unit_type in {"text", "heading", "footnote"}
            and words
            and u.confidence >= 0.8  # low OCR confidence: often garbled (upside-down or decorative text)
            # vision boxes are loose, so a line whose words and numbers the vision read already has is not a gap
            and (
                # word pairs, not single words: a skipped line shares common words ('pension', 'which') with the page
                (sum(p in vlm_pairs for p in zip(words, words[1:])) / (len(words) - 1) if len(words) >= 3
                 else sum(w in vlm_words for w in words) / len(words)) < 0.5
                or any(w not in vlm_words for w in words if w.isdigit())
            )
            and max((_bbox_overlap_ratio(u.bbox_json, c, img_w, img_h) for c in covered), default=0.0) < 0.5
        )

    gaps = [u for u in ocr.units if is_gap(u)]
    if not gaps:
        return vlm
    meta = {**vlm.raw_metadata, "ocr_gap_fill_units": len(gaps)}
    return vlm.model_copy(update={"units": [*vlm.units, *gaps], "raw_metadata": meta})


class ExtractionCache:
    """Disk cache keyed by extractor-specific input hash + extractor config fingerprint."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self._lock = threading.RLock()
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
            unit_id_map: dict[str, str] = {}
            fresh_units = []
            for u in loaded.units:
                new_uid = uuid4()
                unit_id_map[str(u.unit_id)] = str(new_uid)
                fresh_units.append(u.model_copy(update={"unit_id": new_uid}))
            fresh_tables = []
            for t in loaded.tables:
                remapped_fn = [unit_id_map.get(str(fid), str(fid)) for fid in (t.footnote_unit_ids or [])]
                fresh_tables.append(
                    t.model_copy(update={"table_id": uuid4(), "footnote_unit_ids": remapped_fn})
                )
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
        key = self.key_for(input_hash, extractor_name, config_fingerprint)
        path = self.cache_dir / f"{key}.json"
        payload = result.model_dump_json()
        with self._lock:
            tmp_path = self.cache_dir / f".{key}.{uuid4().hex[:8]}.tmp"
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)


class JobCancelledError(RuntimeError):
    """Raised when an asynchronous extraction job is cancelled cleanly at a checkpoint."""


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
        skip_pages: set[int] | None = None,
        on_page_complete: Callable[[RoutedPageResult], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        job_id: UUID | None = None,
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

        skipped = skip_pages or set()
        pending_profiles = [p for p in page_profiles if p.physical_page_num not in skipped]

        # Stage 2 & 3: Lazy per-page render + bounded parallel OCR/extraction pool
        pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        routed_pages: list[RoutedPageResult] = []
        workers = min(max(1, len(pending_profiles)), max(1, self.settings.extraction_ocr_workers))

        if workers <= 1 or len(pending_profiles) <= 1:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                scale = self.settings.render_dpi / 72.0
                matrix = pymupdf.Matrix(scale, scale)
                for profile in pending_profiles:
                    if cancel_check is not None and cancel_check():
                        raise JobCancelledError(
                            f"Extraction cancelled before page {profile.physical_page_num}"
                        )
                    pnum = profile.physical_page_num
                    page_obj = doc.load_page(pnum - 1)
                    raw_png = page_obj.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
                    skip_fine = profile.page_type in {"digital", "vector_outlined"}
                    png_bytes, img_w, img_h, _ = auto_deskew_png(
                        raw_png,
                        hint_orientation=profile.orientation_angle,
                        skip_fine_skew=skip_fine,
                    )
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
                        self._persist_page_result(conn, source_id, routed, job_id=job_id)
                    if on_page_complete is not None:
                        on_page_complete(routed)
            finally:
                doc.close()
        else:
            scale = self.settings.render_dpi / 72.0
            matrix = pymupdf.Matrix(scale, scale)

            def _worker_extract(prof: PageProfile) -> tuple[RoutedPageResult, list[Any]]:
                if cancel_check is not None and cancel_check():
                    raise JobCancelledError(
                        f"Extraction cancelled before page {prof.physical_page_num}"
                    )
                local_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                try:
                    p_obj = local_doc.load_page(prof.physical_page_num - 1)
                    raw_png = p_obj.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
                    skip_fine = prof.page_type in {"digital", "vector_outlined"}
                    png_bytes, img_w, img_h, _ = auto_deskew_png(
                        raw_png,
                        hint_orientation=prof.orientation_angle,
                        skip_fine_skew=skip_fine,
                    )
                    if self.telemetry is not None:
                        with self.telemetry.capture_current_thread() as captured_events:
                            res = self._process_single_page(
                                page_obj=p_obj,
                                profile=prof,
                                pdf_sha256=pdf_sha256,
                                png_bytes=png_bytes,
                                img_w=img_w,
                                img_h=img_h,
                                source_id=source_id,
                            )
                        return res, captured_events
                    res = self._process_single_page(
                        page_obj=p_obj,
                        profile=prof,
                        pdf_sha256=pdf_sha256,
                        png_bytes=png_bytes,
                        img_w=img_w,
                        img_h=img_h,
                        source_id=source_id,
                    )
                    return res, []
                finally:
                    local_doc.close()

            batch_size = max(workers * 4, 8)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start_idx in range(0, len(pending_profiles), batch_size):
                    if cancel_check is not None and cancel_check():
                        raise JobCancelledError("Extraction cancelled between batches")
                    batch = pending_profiles[start_idx : start_idx + batch_size]
                    futs = [pool.submit(_worker_extract, prof) for prof in batch]
                    for fut in futs:
                        routed, captured_events = fut.result()
                        if self.telemetry is not None:
                            for ev in captured_events:
                                self.telemetry.record_event(ev, conn=conn)
                        routed_pages.append(routed)
                        if conn is not None and source_id is not None:
                            self._persist_page_result(conn, source_id, routed, job_id=job_id)
                        if on_page_complete is not None:
                            on_page_complete(routed)

        if conn is not None and source_id is not None:
            if skipped:
                bad_cnt_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM page_manifest
                    WHERE source_id = %s AND status IN ('failed', 'needs_review')
                    """,
                    (str(source_id),),
                ).fetchone()
                overall = "needs_review" if bad_cnt_row and int(bad_cnt_row["cnt"]) > 0 else "extracted"
            else:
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
                       has_table_signals, canonical_objects_json, status
                FROM page_manifest
                WHERE source_id = %s
                ORDER BY physical_page_num
                """,
                (str(source_id),),
            ).fetchall()
            if rows:
                parsed_profiles: list[PageProfile] = []
                for r in rows:
                    row_dict = dict(r)
                    raw_canon = row_dict.pop("canonical_objects_json", None) or []
                    if isinstance(raw_canon, str):
                        raw_canon = json.loads(raw_canon)
                    row_dict["canonical_objects"] = raw_canon
                    parsed_profiles.append(PageProfile.model_validate(row_dict))
                return parsed_profiles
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

        # Tier 1 surgical strip recovery: re-OCR uncovered horizontal text strips & low-conf/garbled units
        if (
            active_report.needs_escalation
            and (
                "uncovered_text_strip" in active_report.reasons
                or "unit_low_conf_or_garble" in active_report.reasons
            )
            and hasattr(self.docling_ext, "recover_uncovered_text_strips")
            and (active_report.uncovered_text_strips or active_report.unit_outlier_bboxes)
        ):
            strip_result = self.docling_ext.recover_uncovered_text_strips(
                png_bytes,
                active_result,
                active_report.uncovered_text_strips,
                active_report.unit_outlier_bboxes,
                source_id=source_id,
            )
            if strip_result is not active_result:
                strip_result = fix_result_ocr_misreads(strip_result)
                strip_report = evaluate_page_completeness(strip_result, png_bytes, self.settings, profile=profile)
                tool_chain = f"{tool_chain}+strip_ocr" if "strip_ocr" not in tool_chain else tool_chain
                active_result = strip_result
                active_report = strip_report
                if not active_report.needs_escalation:
                    return RoutedPageResult(
                        physical_page_num=pnum,
                        selected_tool=tool_chain,
                        escalated_to_vlm=False,
                        status="completed",
                        completeness=active_report,
                        extraction=active_result,
                    )

        # Tier 2 cloud layout specialist if configured, not yet tried, and still failing completeness
        if (
            active_report.needs_escalation
            and "azure_layout" not in tool_chain
            and self.azure_ext.is_configured()
        ):
            az_fp = self.azure_ext.cache_fingerprint()
            cached_az = self.cache.get(png_hash, "azure_layout", az_fp, pnum)
            az_res: PageExtractionResult | None = cached_az
            if az_res is None:
                try:
                    az_res = self.azure_ext.extract_page_png(
                        png_bytes,
                        physical_page_num=pnum,
                        img_width=img_w,
                        img_height=img_h,
                        source_id=source_id,
                    )
                    self.cache.put(png_hash, "azure_layout", az_fp, az_res)
                except AzureQuotaOrOutageError:
                    az_res = None
            if az_res is not None:
                az_report = evaluate_page_completeness(az_res, png_bytes, self.settings, profile=profile)
                tool_chain = f"{tool_chain}->azure_layout"
                if not az_report.needs_escalation:
                    return RoutedPageResult(
                        physical_page_num=pnum,
                        selected_tool=tool_chain,
                        escalated_to_vlm=False,
                        status="completed",
                        completeness=az_report,
                        extraction=az_res,
                    )
                if az_report.extracted_bbox_coverage > active_report.extracted_bbox_coverage:
                    active_result = az_res
                    active_report = az_report

        # Tier 3a: Region-cropped VLM escalation for localized uncovered strips / outliers / charts
        vlm_fp = self.vision_ext.cache_fingerprint()
        if (
            self.settings.enable_region_cropped_vlm
            and hasattr(self.vision_ext, "extract_region_png")
        ):
            crop_routed = self._try_localized_vlm_crops(
                png_bytes=png_bytes,
                img_w=img_w,
                img_h=img_h,
                pnum=pnum,
                profile=profile,
                active_result=active_result,
                active_report=active_report,
                tool_chain=tool_chain,
                vlm_fp=vlm_fp,
                source_id=source_id,
            )
            if crop_routed is not None:
                return crop_routed

        # Tier 3b: Full-page Vision LLM fallback (cache keyed by PNG SHA-256 + model/prompt/schema fingerprint)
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
            vlm_tool = "vision_llm"
            # every vision read: a model can skip a paragraph or a graphic and still pass the coverage check
            if active_result.units:
                # boxes first: the gap-fill looks for OCR lines lying outside every vision box
                vlm_result = align_vision_boxes_to_ocr(vlm_result, active_result, img_w, img_h)
                filled = fill_vision_gaps_from_ocr(vlm_result, active_result, img_w, img_h)
                if filled is not vlm_result:
                    vlm_result = filled
                    vlm_report = evaluate_page_completeness(vlm_result, png_bytes, self.settings, profile=profile)
                    vlm_tool = "vision_llm+ocr_fill"
            status = "escalated" if vlm_report.passed else "partially_completed"
            return RoutedPageResult(
                physical_page_num=pnum,
                selected_tool=f"{tool_chain}->{vlm_tool}",
                escalated_to_vlm=True,
                status=status,
                completeness=vlm_report,
                extraction=vlm_result,
            )

        # Tier 4 zero silent drops: record explicit partial/needs_review/failed status + unresolved strip coords
        has_any_content = active_report.extracted_chars > 0 or len(active_result.tables) > 0
        fallback_status = "needs_review" if has_any_content else "failed"
        active_result.raw_metadata["completeness_reasons"] = active_report.reasons
        if active_report.uncovered_text_strips:
            active_result.raw_metadata["uncovered_text_strips"] = active_report.uncovered_text_strips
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
        canon_types = {r.region_type for r in profile.canonical_objects}
        effective_has_table = profile.has_table_signals or bool(
            canon_types & {"ruled_table", "borderless_shaded_table"}
        )
        has_visual_insert = bool(canon_types & {"chart_or_figure", "embedded_raster_text"})

        is_clean_upright_digital = (
            profile.page_type == "digital"
            and profile.orientation_angle == 0
            and profile.vector_drawing_count < self.settings.grid_table_min_drawings
            and not profile.mixed_native_image
            and not has_visual_insert
        )

        if is_clean_upright_digital:
            return self._extract_pymupdf_cached(
                page_obj=page_obj,
                pdf_sha256=pdf_sha256,
                physical_page_num=pnum,
                source_id=source_id,
            )

        if profile.page_type == "hybrid" or profile.mixed_native_image or (
            profile.page_type == "digital" and has_visual_insert
        ):
            return self._extract_hybrid_page(
                page_obj=page_obj,
                pdf_sha256=pdf_sha256,
                physical_page_num=pnum,
                png_bytes=png_bytes,
                png_hash=png_hash,
                img_w=img_w,
                img_h=img_h,
                source_id=source_id,
                has_table_signals=effective_has_table,
            )

        # Scanned, vector_outlined, rotated, or high-grid tabular page -> Azure Layout or Docling fallback
        return self._extract_layout_with_fallback(
            physical_page_num=pnum,
            png_bytes=png_bytes,
            png_hash=png_hash,
            img_w=img_w,
            img_h=img_h,
            source_id=source_id,
            has_table_signals=effective_has_table,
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
            return fix_result_ocr_misreads(cached_doc)
        res = self.docling_ext.extract_page_png(
            png_bytes,
            physical_page_num=physical_page_num,
            source_id=source_id,
            mode=mode,
        )
        self.cache.put(png_hash, mode, doc_fp, res)  # cache keeps OCR's own text; fixes are re-applied on read
        return fix_result_ocr_misreads(res)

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

    def _try_localized_vlm_crops(
        self,
        *,
        png_bytes: bytes,
        img_w: int,
        img_h: int,
        pnum: int,
        profile: PageProfile,
        active_result: PageExtractionResult,
        active_report: CompletenessReport,
        tool_chain: str,
        vlm_fp: str,
        source_id: UUID | None,
    ) -> RoutedPageResult | None:
        """Escalate only localized failing strips/charts to Vision LLM when whole-page layout is intact."""
        if img_w <= 0 or img_h <= 0:
            return None
        if active_report.table_anomalies:
            return None
        if active_report.mean_confidence < self.settings.confidence_escalation_threshold:
            return None
        whole_page_flags = (
            "sparse_text_for_ink",
            "borderless_table_collapse",
            "unparsed_multicolumn_table",
            "low_mean_confidence",
            "degenerate",
            "sparse_col",
            "box_diagram",  # diagrams need the whole page, not crops
            "ocr_misreads",  # misreads are spread through the text: re-read the whole page
        )
        if any(any(flag in r for flag in whole_page_flags) for r in active_report.reasons):
            return None

        raw_boxes: list[tuple[int, int, int, int]] = []
        for strip in active_report.uncovered_text_strips:
            if len(strip) == 2:
                raw_boxes.append((0, int(strip[0]), img_w, int(strip[1])))
            elif len(strip) == 4:
                raw_boxes.append((int(strip[0]), int(strip[1]), int(strip[2]), int(strip[3])))
        for box in active_report.unit_outlier_bboxes:
            if len(box) == 4:
                raw_boxes.append((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        for u in active_result.units:
            if u.unit_type in {"figure", "chart"} and u.bbox_json is not None:
                raw_boxes.append(u.bbox_json.to_image_px(img_w, img_h))

        if not raw_boxes:
            return None

        pad_x = max(24, int(0.015 * img_w))
        pad_y = max(20, int(0.015 * img_h))
        padded = [
            (
                max(0, bx0 - pad_x),
                max(0, by0 - pad_y),
                min(img_w, bx1 + pad_x),
                min(img_h, by1 + pad_y),
            )
            for bx0, by0, bx1, by1 in raw_boxes
            if bx1 > bx0 and by1 > by0
        ]
        if not padded:
            return None

        # Merge overlapping or nearby crop rectangles
        padded.sort(key=lambda b: (b[1], b[0]))
        merged_crops: list[tuple[int, int, int, int]] = []
        for bx0, by0, bx1, by1 in padded:
            did_merge = False
            for idx, (mx0, my0, mx1, my1) in enumerate(merged_crops):
                if bx0 <= mx1 + 36 and bx1 >= mx0 - 36 and by0 <= my1 + 36 and by1 >= my0 - 36:
                    merged_crops[idx] = (min(mx0, bx0), min(my0, by0), max(mx1, bx1), max(my1, by1))
                    did_merge = True
                    break
            if not did_merge:
                merged_crops.append((bx0, by0, bx1, by1))

        page_area = float(img_w * img_h)
        crop_area = sum(float((x1 - x0) * (y1 - y0)) for x0, y0, x1, y1 in merged_crops)
        if not (1 <= len(merged_crops) <= 3) or (crop_area / page_area) > 0.65:
            return None

        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        full_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if full_img is None:
            return None

        crop_results: list[tuple[tuple[int, int, int, int], PageExtractionResult]] = []
        for cx0, cy0, cx1, cy1 in merged_crops:
            crop_img = full_img[cy0:cy1, cx0:cx1]
            ok, encoded = cv2.imencode(".png", crop_img)
            if not ok:
                return None
            crop_bytes = encoded.tobytes()
            crop_input_hash = hashlib.sha256(
                crop_bytes + f":{cx0}:{cy0}:{cx1}:{cy1}".encode("utf-8")
            ).hexdigest()
            cached_crop = self.cache.get(crop_input_hash, "vision_llm_crop", vlm_fp, pnum)
            if cached_crop is None:
                try:
                    cached_crop = self.vision_ext.extract_region_png(
                        png_bytes,
                        (cx0, cy0, cx1, cy1),
                        physical_page_num=pnum,
                        img_width=img_w,
                        img_height=img_h,
                        source_id=source_id,
                    )
                    self.cache.put(crop_input_hash, "vision_llm_crop", vlm_fp, cached_crop)
                except VisionLLMUnavailableError:
                    return None
            crop_results.append(((cx0, cy0, cx1, cy1), cached_crop))

        crop_bbox_objs = [
            BBox(
                x0=float(cx0),
                y0=float(cy0),
                x1=float(cx1),
                y1=float(cy1),
                coord_space="image_px",
                width=float(img_w),
                height=float(img_h),
            )
            for cx0, cy0, cx1, cy1 in merged_crops
        ]

        kept_units: list[ExtractedUnit] = []
        for u in active_result.units:
            if u.bbox_json is not None and (
                u.unit_type in {"figure", "chart"}
                or u.confidence < self.settings.unit_outlier_confidence_threshold
            ):
                if any(_bbox_overlap_ratio(u.bbox_json, cb, img_w, img_h) > 0.35 for cb in crop_bbox_objs):
                    continue
            kept_units.append(u)

        kept_tables = list(active_result.tables)
        for _, cres in crop_results:
            kept_units.extend(cres.units)
            kept_tables.extend(cres.tables)

        confs = [u.confidence for u in kept_units] + [t.confidence for t in kept_tables]
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        merged_result = PageExtractionResult(
            physical_page_num=pnum,
            extractor=f"{active_result.extractor}+vision_llm_crop",
            extractor_version=f"{active_result.extractor_version}+crop",
            units=kept_units,
            tables=kept_tables,
            mean_confidence=round(mean_conf, 4),
            has_figure_or_chart=any(u.unit_type in {"figure", "chart"} for u in kept_units),
            from_cache=all(r.from_cache for _, r in crop_results),
            raw_metadata={**active_result.raw_metadata, "vlm_crop_count": len(crop_results)},
        )
        merged_report = evaluate_page_completeness(merged_result, png_bytes, self.settings, profile=profile)
        if not merged_report.passed:
            return None

        return RoutedPageResult(
            physical_page_num=pnum,
            selected_tool=f"{tool_chain}->vision_llm_crop",
            escalated_to_vlm=True,
            status="escalated",
            completeness=merged_report,
            extraction=merged_result,
        )

    @staticmethod
    def _persist_page_result(
        conn: psycopg.Connection,
        source_id: UUID,
        routed: RoutedPageResult,
        *,
        job_id: UUID | None = None,
        notes: str | None = None,
    ) -> UUID:
        """Persist a new immutable extraction_run version, its units/tables/bbox_json, and validation_findings."""
        pnum = routed.physical_page_num

        ver_row = conn.execute(
            """
            SELECT COALESCE(MAX(version_num), 0) AS max_ver
            FROM extraction_runs
            WHERE source_id = %s AND physical_page_num = %s
            """,
            (str(source_id), pnum),
        ).fetchone()
        next_ver = int(ver_row["max_ver"]) + 1 if ver_row else 1

        prev_row = conn.execute(
            """
            SELECT run_id, completeness_passed, selected_tool
            FROM extraction_runs
            WHERE source_id = %s AND physical_page_num = %s AND is_current = TRUE
            LIMIT 1
            """,
            (str(source_id), pnum),
        ).fetchone()
        prev_run_id = str(prev_row["run_id"]) if prev_row else None

        def _vision_read(tool: str | None) -> bool:
            return str(tool or "").rsplit("->", 1)[-1].startswith("vision_llm")

        prev_passed = bool(prev_row is not None and prev_row["completeness_passed"])
        if prev_passed:
            # a stored pass predates later checks: re-check the stored tables' totals
            prev_tables = conn.execute(
                "SELECT table_title, flattened_headers, rows_json FROM structured_tables WHERE extraction_run_id = %s",
                (prev_run_id,),
            ).fetchall()
            prev_passed = not find_total_mismatches([dict(t) for t in prev_tables])

        # A failing vision re-read never replaces a passing vision read (vision models vary between calls and
        # versions), and a failing OCR fallback never replaces any vision read. Both are kept for audit only.
        # An OCR read is replaced: the router escalates only when that read fails today's checks.
        keep_previous = bool(
            prev_row is not None
            and _vision_read(prev_row["selected_tool"])
            and not routed.completeness.passed
            and (
                (prev_passed and _vision_read(routed.selected_tool))
                # the vision call failed (e.g. HTTP 503) and the router fell back to the OCR read it escalated from
                or not _vision_read(routed.selected_tool)
            )
        )
        if keep_previous:
            notes = f"{notes + '; ' if notes else ''}failed re-read: kept current run {prev_run_id}"

        issues_list = list(dict.fromkeys(routed.completeness.reasons))
        run_row = conn.execute(
            """
            INSERT INTO extraction_runs (
                source_id, physical_page_num, version_num, job_id,
                selected_tool, extractor_version, escalated_to_vlm, status,
                ink_coverage_ratio, extracted_bbox_coverage, confidence,
                completeness_passed, issues_json, is_current, notes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, FALSE, %s)
            RETURNING run_id
            """,
            (
                str(source_id),
                pnum,
                next_ver,
                str(job_id) if job_id is not None else None,
                routed.selected_tool,
                routed.extraction.extractor_version,
                routed.escalated_to_vlm,
                routed.status,
                routed.completeness.ink_coverage_ratio,
                routed.completeness.extracted_bbox_coverage,
                routed.completeness.mean_confidence,
                routed.completeness.passed,
                json.dumps(issues_list),
                notes,
            ),
        ).fetchone()
        assert run_row is not None
        new_run_id = UUID(str(run_row["run_id"]))

        if not keep_previous:
            if prev_run_id is not None:
                conn.execute(
                    """
                    UPDATE extraction_runs
                    SET is_current = FALSE, superseded_by_run_id = %s
                    WHERE run_id = %s
                    """,
                    (str(new_run_id), prev_run_id),
                )
            conn.execute(
                "UPDATE extraction_runs SET is_current = TRUE WHERE run_id = %s",
                (str(new_run_id),),
            )

        # Avoid primary-key collisions when persisting a re-extraction while keeping history immutable.
        candidate_unit_ids = [str(u.unit_id) for u in routed.extraction.units]
        existing_unit_ids: set[str] = set()
        if candidate_unit_ids:
            existing_rows = conn.execute(
                "SELECT unit_id FROM extracted_units WHERE unit_id = ANY(%s::uuid[])",
                (candidate_unit_ids,),
            ).fetchall()
            existing_unit_ids = {str(r["unit_id"]) for r in existing_rows}

        unit_id_map: dict[str, str] = {}
        for unit in routed.extraction.units:
            old_uid = str(unit.unit_id)
            if old_uid in existing_unit_ids or old_uid in unit_id_map.values():
                fresh_uid = uuid4()
                unit_id_map[old_uid] = str(fresh_uid)
                unit.unit_id = fresh_uid
            else:
                unit_id_map[old_uid] = old_uid

            conn.execute(
                """
                INSERT INTO extracted_units (
                    unit_id, source_id, physical_page_num, unit_type,
                    heading_path, content_text, structured_json, bbox_json,
                    confidence, extractor, extraction_run_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)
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
                    str(new_run_id),
                ),
            )

        candidate_table_ids = [str(t.table_id) for t in routed.extraction.tables]
        existing_table_ids: set[str] = set()
        if candidate_table_ids:
            existing_t_rows = conn.execute(
                "SELECT table_id FROM structured_tables WHERE table_id = ANY(%s::uuid[])",
                (candidate_table_ids,),
            ).fetchall()
            existing_table_ids = {str(r["table_id"]) for r in existing_t_rows}

        used_tids: set[str] = set()
        for tbl in routed.extraction.tables:
            old_tid = str(tbl.table_id)
            if old_tid in existing_table_ids or old_tid in used_tids:
                tbl.table_id = uuid4()
            used_tids.add(str(tbl.table_id))
            remapped_footnotes = [
                unit_id_map.get(str(fid), str(fid)) for fid in (tbl.footnote_unit_ids or [])
            ]
            tbl.footnote_unit_ids = remapped_footnotes

            conn.execute(
                """
                INSERT INTO structured_tables (
                    table_id, source_id, physical_page_num, table_title,
                    flattened_headers, rows_json, markdown_text, detected_unit,
                    footnote_unit_ids, row_count, col_count, integrity_status,
                    extraction_run_id, bbox_json, confidence, extractor
                )
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s, %s, %s::jsonb, %s, %s)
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
                    json.dumps(remapped_footnotes),
                    tbl.row_count,
                    tbl.col_count,
                    tbl.integrity_status,
                    str(new_run_id),
                    tbl.bbox_json.model_dump_json() if tbl.bbox_json else None,
                    tbl.confidence,
                    tbl.extractor or routed.selected_tool,
                ),
            )

        if keep_previous:
            logger.warning(
                "page %s: failed vision re-read %s kept for audit; current run %s stays", pnum, new_run_id, prev_run_id
            )
            return new_run_id

        if routed.completeness.passed:
            conn.execute(
                """
                UPDATE validation_findings
                SET resolved = TRUE
                WHERE source_id = %s AND physical_page_num = %s
                  AND (run_id IS NULL OR run_id <> %s)
                  AND resolved = FALSE
                """,
                (str(source_id), pnum, str(new_run_id)),
            )

        finding_severity = "error" if routed.status in {"failed", "needs_review"} else "warning"
        finding_details = json.dumps(
            {
                "uncovered_text_strips": routed.completeness.uncovered_text_strips,
                "table_anomalies": routed.completeness.table_anomalies,
                "unit_outlier_bboxes": routed.completeness.unit_outlier_bboxes,
                "low_conf_outlier_count": routed.completeness.low_conf_outlier_count,
                "garbled_unit_count": routed.completeness.garbled_unit_count,
            }
        )
        for reason in issues_list:
            code = reason.split(":", 1)[0].strip() or "completeness_issue"
            conn.execute(
                """
                INSERT INTO validation_findings (
                    run_id, source_id, physical_page_num, finding_code,
                    severity, message, details_json, resolved
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, FALSE)
                """,
                (
                    str(new_run_id),
                    str(source_id),
                    pnum,
                    code,
                    finding_severity,
                    reason,
                    finding_details,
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
                status = %s,
                current_run_id = %s
            WHERE source_id = %s AND physical_page_num = %s
            """,
            (
                routed.selected_tool,
                routed.escalated_to_vlm,
                routed.completeness.ink_coverage_ratio,
                routed.completeness.extracted_bbox_coverage,
                routed.completeness.mean_confidence,
                routed.status,
                str(new_run_id),
                str(source_id),
                pnum,
            ),
        )
        return new_run_id
