"""R04: Token-safe chunker using BAAI/bge-base-en-v1.5's tokenizer (<= 420 tokens/chunk)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from src.config import Settings, get_settings

ChunkType = Literal["prose", "table_row_group", "figure", "email_message"]


class ChunkRecord(BaseModel):
    """Token-safe chunk ready for embedding and PostgreSQL persistence."""

    chunk_id: UUID = Field(default_factory=uuid4)
    thread_id: UUID | None = None
    source_id: UUID | None = None
    physical_page_num: int | None = None
    chunk_type: ChunkType
    parent_table_id: UUID | None = None
    logical_table_id: UUID | None = None
    token_count: int = Field(ge=0, le=420)
    content_text: str
    extraction_run_id: UUID | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


@lru_cache(maxsize=4)
def get_bge_tokenizer(model_name: str = "BAAI/bge-base-en-v1.5") -> Tokenizer:
    """Load the actual BGE HuggingFace tokenizer with truncation & padding disabled."""
    tok: Tokenizer | None = None

    # 1. Try fastembed's local cached tokenizer.json first (avoids duplicate downloads)
    try:
        from fastembed import TextEmbedding

        embedder = TextEmbedding(model_name=model_name)
        base_tok = getattr(getattr(embedder, "model", None), "tokenizer", None)
        if base_tok is not None:
            # Clone via JSON serialization so we never mutate fastembed's shared tokenizer settings
            tok = Tokenizer.from_str(base_tok.to_str())
    except Exception:
        tok = None

    # 2. Fallback: download/load tokenizer.json directly via huggingface_hub
    if tok is None:
        from huggingface_hub import hf_hub_download

        tok_path = Path(hf_hub_download(repo_id=model_name, filename="tokenizer.json"))
        tok = Tokenizer.from_file(str(tok_path))

    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str, model_name: str = "BAAI/bge-base-en-v1.5") -> int:
    """Count exact BGE tokens (including [CLS]/[SEP] special tokens)."""
    if not text:
        return 0
    tok = get_bge_tokenizer(model_name)
    return len(tok.encode(text, add_special_tokens=True).ids)


def _trim_to_max_tokens(
    text: str,
    max_tokens: int,
    model_name: str,
) -> str:
    """Guarantee count_tokens(text) <= max_tokens even after BPE/WordPiece re-tokenization."""
    tok = get_bge_tokenizer(model_name)
    offsets = tok.encode(text, add_special_tokens=False).offsets
    # Reserve 2 tokens for [CLS]/[SEP]
    n = min(len(offsets), max(1, max_tokens - 2))
    # Slice the original text by character offsets: decoding the uncased WordPiece ids would
    # lower-case it and re-space punctuation ("HM Treasury's 1.7%" -> "hm treasury ' s 1. 7 %").
    candidate = text[: offsets[n - 1][1]].strip() if n else ""
    while candidate and count_tokens(candidate, model_name) > max_tokens and n > 1:
        n = max(1, n - 4)
        candidate = text[: offsets[n - 1][1]].strip()
    return candidate


_FIGURE_PERIOD_LINE = "Values without a period are for "


def split_figure_text(text: str, *, max_tokens: int, overlap_tokens: int, prefix: str, model_name: str) -> list[str]:
    """Split a figure's text like prose, repeating its period line in every piece so each chunk keeps it."""
    lines = text.splitlines()
    period_lines = [ln for ln in lines if ln.startswith(_FIGURE_PERIOD_LINE)]
    if period_lines:
        prefix = f"{prefix}{period_lines[0]}\n"
        text = "\n".join(ln for ln in lines if ln != period_lines[0])
    return split_text_token_safe(
        text, max_tokens=max_tokens, overlap_tokens=overlap_tokens, prefix=prefix, model_name=model_name
    )


def split_text_token_safe(
    text: str,
    *,
    max_tokens: int = 420,
    overlap_tokens: int = 50,
    prefix: str = "",
    model_name: str = "BAAI/bge-base-en-v1.5",
) -> list[str]:
    """Split arbitrary text into <= max_tokens chunks with ~overlap_tokens overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []

    full = f"{prefix}{cleaned}".strip() if prefix else cleaned
    if count_tokens(full, model_name) <= max_tokens:
        return [full]

    tok = get_bge_tokenizer(model_name)
    prefix_tokens = count_tokens(prefix, model_name) if prefix else 0
    # Leave room for prefix + [CLS]/[SEP] + small WordPiece merge margin
    body_budget = max(32, max_tokens - prefix_tokens - 6)
    safe_overlap = min(max(0, overlap_tokens), body_budget // 2)

    # First try splitting by paragraph/sentence boundaries, falling back to token-ID windows
    offsets = tok.encode(cleaned, add_special_tokens=False).offsets
    step = max(1, body_budget - safe_overlap)

    chunks: list[str] = []
    start = 0
    while start < len(offsets):
        end = min(len(offsets), start + body_budget)
        # verbatim slice of the source text (see _trim_to_max_tokens), widened/narrowed to whole words
        a, b = offsets[start][0], offsets[end - 1][1]
        while a > 0 and not cleaned[a - 1].isspace():
            a -= 1
        if end < len(offsets) and b < len(cleaned) and not cleaned[b].isspace():
            cut = cleaned.rfind(" ", a, b), cleaned.rfind("\n", a, b)
            b = max(cut) if max(cut) > a else b
        window_text = cleaned[a:b].strip()
        piece = f"{prefix}{window_text}".strip() if prefix else window_text
        if count_tokens(piece, model_name) > max_tokens:
            piece = _trim_to_max_tokens(piece, max_tokens, model_name)
        if piece:
            chunks.append(piece)
        if end >= len(offsets):
            break
        start += step

    return chunks


def _norm_bbox_coords(bbox: Any) -> tuple[float, float, float, float] | None:
    """Normalize a BBox dict, model, or JSON string into [0..1] (x0, y0, x1, y1)."""
    if bbox is None:
        return None
    if isinstance(bbox, str):
        try:
            bbox = json.loads(bbox)
        except json.JSONDecodeError:
            return None
    if hasattr(bbox, "model_dump"):
        bbox = bbox.model_dump()
    if not isinstance(bbox, dict):
        return None
    try:
        x0 = float(bbox["x0"])
        y0 = float(bbox["y0"])
        x1 = float(bbox["x1"])
        y1 = float(bbox["y1"])
    except (KeyError, TypeError, ValueError):
        return None
    coord_space = str(bbox.get("coord_space") or "image_px")
    if coord_space == "norm_1000":
        src_w, src_h = 1000.0, 1000.0
    else:
        src_w = float(bbox.get("width") or 0.0)
        src_h = float(bbox.get("height") or 0.0)
    if src_w <= 0.0 or src_h <= 0.0:
        return None
    nx0 = max(0.0, min(1.0, min(x0, x1) / src_w))
    ny0 = max(0.0, min(1.0, min(y0, y1) / src_h))
    nx1 = max(0.0, min(1.0, max(x0, x1) / src_w))
    ny1 = max(0.0, min(1.0, max(y0, y1) / src_h))
    return nx0, ny0, nx1, ny1



# these extractors label each line with the last heading met going row by row across the whole page, which
# crosses columns; the chunker recomputes their sections in reading order (vision-model sections are kept)
_ROW_ORDER_SECTION_EXTRACTORS = ("docling", "pymupdf", "strip_ocr")


def _continues_sentence(text: str) -> bool:
    """A 'heading' starting in lowercase is a body line the extractor mistyped (or a title's wrapped tail).
    A leading 'l' before a consonant is OCR's reading of a capital I ('ldentifying')."""
    return text[:1].islower() and not re.match(r"l[b-df-hj-km-np-tv-xz]", text)


def _heading_blocks(units: list[dict[str, Any]]) -> dict[int, str]:
    """Join a heading split over stacked lines (same left edge, no gap; a short line between two such heading
    lines counts too) into one title. Returns {index of each line in a block: the joined title}."""
    def box(i: int):
        return _norm_bbox_coords(units[i].get("bbox_json"))

    def stacked(i: int, j: int) -> bool:
        a, b = box(i), box(j)
        return a is not None and b is not None and abs(a[0] - b[0]) < 0.01 and -0.002 <= b[1] - a[3] < 0.012

    def is_heading(i: int) -> bool:
        return str(units[i].get("unit_type") or "").lower() == "heading"

    def text(i: int) -> str:
        return re.sub(r"\s+", " ", str(units[i].get("content_text") or "")).strip()

    def title_line_above(i: int) -> bool:
        # first line of a wrapped title typed as body text: short, no closing punctuation, set flush on top
        # of the heading in (nearly) the heading's type size; a paragraph's last line is smaller than a heading
        a, b = box(i - 1), box(i)
        t = text(i - 1)
        return (i > 0 and not is_heading(i - 1) and a is not None and b is not None and 0 < len(t) <= 40
                and t[-1] not in ".,;:" and stacked(i - 1, i) and 0.8 <= (a[3] - a[1]) / max(b[3] - b[1], 1e-6) <= 1.25
                and not (i >= 2 and not is_heading(i - 2) and stacked(i - 2, i - 1)))  # a title starts after a gap

    out: dict[int, str] = {}
    i, n = 0, len(units)
    while i < n:
        if not is_heading(i) or (_continues_sentence(text(i)) and not title_line_above(i)):
            i += 1
            continue
        block, j = ([i - 1, i] if title_line_above(i) else [i]), i + 1
        while j < n:
            if is_heading(j) and stacked(block[-1], j):
                block.append(j)
                j += 1
            elif (j + 1 < n and is_heading(j + 1) and len(text(j)) <= 40 and not text(j).endswith(".")
                  and stacked(block[-1], j) and stacked(j, j + 1)):
                block += [j, j + 1]
                j += 2
            else:
                break
        if len(block) > 1:
            title = " ".join(text(k) for k in block)[:220]
            out.update({k: title for k in block})
        i = j
    return out


def _running_furniture(units: list[dict[str, Any]]) -> set[str]:
    """unit_ids of running headers/footers: lines in the top 4% / bottom 7% band that are a bare page number or
    whose text (digits ignored) recurs in that band on 3+ pages. Position alone is not enough: a last-page
    contact line can sit in the bottom band too."""
    band: list[tuple[str, str, int]] = []
    for u in units:
        box = _norm_bbox_coords(u.get("bbox_json"))
        if box is not None and (box[3] <= 0.04 or box[1] >= 0.93):
            txt = re.sub(r"\s+", " ", str(u.get("content_text") or "")).strip().lower()
            band.append((str(u.get("unit_id", "")), txt, int(u.get("physical_page_num") or 0)))
    pages_with: dict[str, set[int]] = {}
    for _, txt, pnum in band:
        pages_with.setdefault(re.sub(r"\d+", "#", txt), set()).add(pnum)
    return {
        uid for uid, txt, _ in band
        if re.fullmatch(r"\d{1,4}", txt) or len(pages_with[re.sub(r"\d+", "#", txt)]) >= 3
    }


def _reading_order(units: list[dict[str, Any]], furniture: set[str] | None = None) -> list[dict[str, Any]]:
    """Order one page's units for reading: full-width lines and headings alone on their row split the page into
    bands, and inside a band
    each column (units whose x-ranges overlap) is read top-down, left column first. Callers load units
    ORDER BY unit_id (random UUIDs), so the incoming order carries no meaning when boxes exist."""
    boxed = [(b, u) for u in units if (b := _norm_bbox_coords(u.get("bbox_json"))) is not None]
    if len(boxed) < len(units):  # shortcut: without boxes for every unit, keep the given order
        return units
    boxed.sort(key=lambda bu: (bu[0][1], bu[0][0]))
    # running header/footer lines would join a body column and reorder it: read them first / last
    furniture = furniture or set()
    is_furn = lambda u: str(u.get("unit_id", "")) in furniture  # noqa: E731
    top = [u for b, u in boxed if is_furn(u) and b[1] < 0.5]
    bottom = [u for b, u in boxed if is_furn(u) and b[1] >= 0.5]
    boxed = [(b, u) for b, u in boxed if not is_furn(u)]
    ordered: list[dict[str, Any]] = list(top)
    band: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []

    def flush() -> None:
        columns: list[list] = []  # [x0, x1, members]
        for b, u in band:
            overlaps = [(min(b[2], c[1]) - max(b[0], c[0]), c) for c in columns if b[0] < c[1] and b[2] > c[0]]
            col = max(overlaps, key=lambda oc: oc[0])[1] if overlaps else None  # the column it mostly sits in
            if col is None:
                columns.append([b[0], b[2], [u]])
            else:
                col[0], col[1] = min(col[0], b[0]), max(col[1], b[2])
                col[2].append(u)
        for col in sorted(columns, key=lambda c: c[0]):
            ordered.extend(col[2])  # band is already sorted top-down
        band.clear()

    def alone_on_row(b: tuple[float, float, float, float]) -> bool:
        # nothing else shares this line's vertical extent: a section heading or full line between blocks
        return not any(o is not b and o[1] < b[3] - 0.002 and o[3] > b[1] + 0.002 for o, _ in boxed)

    def neighbour_column_ended(i: int, b: tuple[float, float, float, float]) -> bool:
        # a band column beside the heading with nothing below it: the heading is inside its own column
        # (that column just runs on after the other ended), not a break across the page
        below = [o for o, _ in boxed[i + 1:] if o[1] < 0.93]
        return any(
            not (c[0] < b[2] and c[2] > b[0]) and not any(o[0] < c[2] and o[2] > c[0] for o in below)
            for c, _ in band
        )

    for i, (b, u) in enumerate(boxed):
        # full-width line, or a heading alone on its row (a section break); plain lone lines are left alone:
        # OCR line jitter in two-column text would otherwise split the columns
        is_lone_heading = (
            str(u.get("unit_type") or "").lower() == "heading"
            and not _continues_sentence(str(u.get("content_text") or "").strip())
            and alone_on_row(b)
            and not neighbour_column_ended(i, b)
        )
        if b[2] - b[0] > 0.55 or is_lone_heading:
            flush()
            ordered.append(u)
        else:
            band.append((b, u))
    flush()
    return ordered + bottom


def _resolve_table_heading_context(
    table: dict[str, Any],
    page_units: list[dict[str, Any]],
) -> tuple[str | None, list[str]]:
    """Resolve nearest preceding heading/title/banner above a table plus top-12% running header."""
    if not page_units:
        return None, []

    table_box = _norm_bbox_coords(table.get("bbox_json"))
    table_y0 = table_box[1] if table_box is not None else None

    # Gather same-page candidates ordered top-to-bottom
    indexed_candidates: list[tuple[float, float, int, str, str, str]] = []
    for idx, u in enumerate(page_units):
        uid = str(u.get("unit_id") or "").strip()
        utype = str(u.get("unit_type") or "text").strip().lower()
        txt = re.sub(r"\s+", " ", str(u.get("content_text") or "")).strip()
        if not txt or utype in {"footnote", "figure", "chart"}:
            continue
        if re.fullmatch(r"\d{1,4}", txt):
            continue
        box = _norm_bbox_coords(u.get("bbox_json"))
        uy0 = box[1] if box is not None else float(idx) * 0.01
        uy1 = box[3] if box is not None else uy0
        # Skip bottom-margin running footers
        if box is not None and uy0 >= 0.88:
            continue
        if table_y0 is not None and box is not None and uy1 > table_y0 + 0.015:
            continue
        indexed_candidates.append((uy0, uy1, idx, uid, utype, txt))

    if not indexed_candidates:
        return None, []

    indexed_candidates.sort(key=lambda item: (item[0], item[2]))

    page_boxes = [b for u in page_units if (b := _norm_bbox_coords(u.get("bbox_json"))) is not None]

    def _has_row_neighbour(idx: int) -> bool:
        # text beside it on the same row: the top block of a section (e.g. a KPI box), not a page banner
        box = _norm_bbox_coords(page_units[idx].get("bbox_json"))
        if box is None:
            return False
        return any(
            o != box and o[1] < box[3] - 0.002 and o[3] > box[1] + 0.002 and (o[0] >= box[2] or o[2] <= box[0])
            for o in page_boxes
        )

    def _below_body_text(idx: int) -> bool:
        # a sentence above it (text carried over from the previous page): a figure/section title, not a banner
        box = _norm_bbox_coords(page_units[idx].get("bbox_json"))
        if box is None:
            return False
        for u in page_units:
            ob = _norm_bbox_coords(u.get("bbox_json"))
            txt = re.sub(r"\s+", " ", str(u.get("content_text") or "")).strip()
            is_body = str(u.get("unit_type") or "text").lower() not in {"heading", "title"}
            # "19. Provisions" style numbering is not a sentence: need a full stop after a lowercase word
            if ob is not None and ob[3] <= box[1] + 0.002 and is_body and re.search(r"[a-z)]\.(?:\s+[A-Z]|$)", txt):
                return True
        return False

    # 1. Running header / top-12% banner candidates (explicit headings or short non-prose banner text)
    top_banners = [
        item
        for item in indexed_candidates
        if item[0] <= 0.12
        and len(item[5]) <= 180
        and (item[4] == "heading" or (item[5].count(". ") == 0 and not item[5].endswith(".")))
        and not _has_row_neighbour(item[2])
        and not _below_body_text(item[2])
    ]

    # 2. Nearest preceding explicit heading strictly above table.y0 (or upper 70% when table_y0 is unknown)
    heading_cands = [
        item
        for item in indexed_candidates
        if item[4] == "heading"
        and len(item[5]) <= 220
        and (table_y0 is not None or item[0] <= 0.70)
    ]

    chosen: list[tuple[float, float, int, str, str, str]] = []
    seen_uids: set[str] = set()
    seen_texts: list[str] = []

    def _add_candidate(item: tuple[float, float, int, str, str, str]) -> None:
        _, _, _, uid, _, txt = item
        low = txt.lower()
        # Deduplicate exact or fully subsumed header fragments
        if uid and uid in seen_uids:
            return
        if any(low == prev or low in prev for prev in seen_texts):
            if uid:
                seen_uids.add(uid)
            return
        # If a newer longer title subsumes an earlier fragment, keep both IDs for highlighting
        chosen.append(item)
        if uid:
            seen_uids.add(uid)
        seen_texts.append(low)

    for b in top_banners:
        _add_candidate(b)

    if heading_cands:
        # Closest heading above table (largest uy1 <= table_y0)
        nearest_heading = max(heading_cands, key=lambda item: (item[1], item[2]))
        _add_candidate(nearest_heading)
    elif not top_banners:
        # Fallback: nearest concise title-like text block strictly above table
        title_like = [
            item
            for item in indexed_candidates
            if len(item[5]) <= 140
            and item[5].count(". ") == 0
            and not item[5].endswith(".")
            and (table_y0 is not None or item[0] <= 0.50)
        ]
        if title_like:
            _add_candidate(max(title_like, key=lambda item: (item[1], item[2])))

    if not chosen:
        return None, []

    chosen.sort(key=lambda item: (item[0], item[2]))
    parts = [item[5] for item in chosen]
    heading_path = " > ".join(parts)
    if len(heading_path) > 220:
        heading_path = heading_path[:217].rstrip() + "..."
    linked_unit_ids = [item[3] for item in chosen if item[3]]
    return heading_path, linked_unit_ids


def _format_row_markdown(cells: list[str], col_count: int) -> str:
    padded = [
        (cells[i] if i < len(cells) else "").replace("|", "\\|").replace("\n", " ").strip()
        for i in range(col_count)
    ]
    return "| " + " | ".join(padded) + " |"


class BGEChunker:
    """Produces <= 420-token chunks for prose, figures, header-repeating table row-groups, and emails."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.embedding_model
        self.max_tokens = min(420, self.settings.max_chunk_tokens)
        self.prose_overlap_tokens = 50

    def chunk_extracted_units(
        self,
        units: list[dict[str, Any]],
        *,
        thread_id: UUID | None,
        source_id: UUID,
        attachment_filename: str = "",
    ) -> list[ChunkRecord]:
        """Group extracted prose units by heading hierarchy and chunk figures cleanly."""
        chunks: list[ChunkRecord] = []

        # Process page-by-page preserving input order
        by_page: dict[int, list[dict[str, Any]]] = {}
        for u in units:
            pnum = int(u["physical_page_num"])
            by_page.setdefault(pnum, []).append(u)

        furniture = _running_furniture(units)
        for pnum in sorted(by_page):
            page_units = _reading_order(by_page[pnum], furniture)
            prose_groups: list[tuple[str | None, list[str], list[str]]] = []
            figure_units: list[dict[str, Any]] = []

            section: str | None = None  # nearest heading so far, for units the extractor left without one
            joined_titles = _heading_blocks(page_units)
            for idx, u in enumerate(page_units):
                utype = str(u.get("unit_type", "text"))
                content = str(u.get("content_text") or "").strip()
                if not content:
                    continue
                heading_path = u.get("heading_path")
                if str(u.get("extractor") or "").startswith(_ROW_ORDER_SECTION_EXTRACTORS):
                    heading_path = None  # recomputed below in reading order
                    u = {**u, "heading_path": None}
                if idx in joined_titles:
                    section = heading_path or joined_titles[idx]
                elif utype == "heading" and not _continues_sentence(content):
                    section = heading_path or re.sub(r"\s+", " ", content)[:220]
                if not heading_path and section and str(u.get("unit_id", "")) not in furniture:
                    heading_path = section
                    u = {**u, "heading_path": heading_path}
                if utype in {"figure", "chart"}:
                    figure_units.append(u)
                    continue
                if prose_groups and prose_groups[-1][0] == heading_path:
                    prose_groups[-1][1].append(content)
                    prose_groups[-1][2].append(str(u.get("unit_id", "")))
                else:
                    prose_groups.append((heading_path, [content], [str(u.get("unit_id", ""))]))

            # 1. Prose chunks grouped by heading hierarchy with ~50-token overlap
            page_run_id_raw = next(
                (u.get("extraction_run_id") for u in page_units if u.get("extraction_run_id")),
                None,
            )
            page_run_id = UUID(str(page_run_id_raw)) if page_run_id_raw else None

            for heading_path, texts, unit_ids in prose_groups:
                prefix = f"[Section: {heading_path}]\n" if heading_path else ""
                combined = "\n\n".join(texts)
                for piece in split_text_token_safe(
                    combined,
                    max_tokens=self.max_tokens,
                    overlap_tokens=self.prose_overlap_tokens,
                    prefix=prefix,
                    model_name=self.model_name,
                ):
                    tok_cnt = count_tokens(piece, self.model_name)
                    chunks.append(
                        ChunkRecord(
                            thread_id=thread_id,
                            source_id=source_id,
                            physical_page_num=pnum,
                            chunk_type="prose",
                            parent_table_id=None,
                            token_count=tok_cnt,
                            content_text=piece,
                            extraction_run_id=page_run_id,
                            metadata_json={
                                "heading_path": heading_path,
                                "attachment_filename": attachment_filename,
                                "unit_ids": [uid for uid in unit_ids if uid],
                            },
                        )
                    )

            # 2. Figure / chart chunks
            for fig in figure_units:
                fig_run_raw = fig.get("extraction_run_id") or page_run_id_raw
                fig_run_id = UUID(str(fig_run_raw)) if fig_run_raw else None
                heading_path = fig.get("heading_path")
                prefix = f"[Figure | Section: {heading_path}]\n" if heading_path else "[Figure]\n"
                for piece in split_figure_text(
                    str(fig.get("content_text") or ""),
                    max_tokens=self.max_tokens,
                    overlap_tokens=self.prose_overlap_tokens,
                    prefix=prefix,
                    model_name=self.model_name,
                ):
                    tok_cnt = count_tokens(piece, self.model_name)
                    chunks.append(
                        ChunkRecord(
                            thread_id=thread_id,
                            source_id=source_id,
                            physical_page_num=pnum,
                            chunk_type="figure",
                            parent_table_id=None,
                            token_count=tok_cnt,
                            content_text=piece,
                            extraction_run_id=fig_run_id,
                            metadata_json={
                                "heading_path": heading_path,
                                "attachment_filename": attachment_filename,
                                "unit_id": str(fig.get("unit_id", "")),
                                "unit_type": fig.get("unit_type"),
                            },
                        )
                    )

        return chunks

    def chunk_structured_tables(
        self,
        tables: list[dict[str, Any]],
        *,
        thread_id: UUID | None,
        source_id: UUID,
        attachment_filename: str = "",
        units: list[dict[str, Any]] | None = None,
    ) -> list[ChunkRecord]:
        """Index structured_tables as header-repeating row-group sub-chunks with spatial heading context."""
        chunks: list[ChunkRecord] = []
        units_by_page: dict[int, list[dict[str, Any]]] = {}
        for u in units or []:
            if u.get("physical_page_num") is not None:
                units_by_page.setdefault(int(u["physical_page_num"]), []).append(u)

        for tbl in tables:
            table_id = UUID(str(tbl["table_id"]))
            tbl_run_raw = tbl.get("extraction_run_id")
            tbl_run_id = UUID(str(tbl_run_raw)) if tbl_run_raw else None
            tbl_logical_raw = tbl.get("logical_table_id")
            tbl_logical_id = UUID(str(tbl_logical_raw)) if tbl_logical_raw else None
            pnum = int(tbl["physical_page_num"])
            table_title = tbl.get("table_title")
            detected_unit = tbl.get("detected_unit")
            headers = list(tbl.get("flattened_headers") or [])
            rows = list(tbl.get("rows_json") or [])
            if isinstance(headers, str):
                headers = json.loads(headers)
            if isinstance(rows, str):
                rows = json.loads(rows)

            col_count = max([len(headers), *(len(r) for r in rows)], default=0)
            if col_count == 0:
                continue

            heading_path, linked_unit_ids = _resolve_table_heading_context(
                tbl, units_by_page.get(pnum, [])
            )
            inherited_hp = str(tbl.get("inherited_heading_path") or "").strip() or None
            if inherited_hp and (heading_path is None or int(tbl.get("segment_order") or 1) > 1):
                heading_path = inherited_hp

            norm_headers = [
                str(headers[i] if i < len(headers) else f"col_{i + 1}")
                for i in range(col_count)
            ]
            section_line = f"[Section: {heading_path}]\n" if heading_path else ""
            title_parts: list[str] = []
            if table_title and (not heading_path or str(table_title).strip().lower() not in heading_path.lower()):
                title_parts.append(f"Table: {table_title}")
            if detected_unit:
                title_parts.append(f"Unit: {detected_unit}")
            title_line = ("[" + " | ".join(title_parts) + "]\n") if title_parts else ""

            header_md = _format_row_markdown(norm_headers, col_count)
            sep_md = "| " + " | ".join(["---"] * col_count) + " |"
            header_block = f"{section_line}{title_line}{header_md}\n{sep_md}"

            # Ensure even header_block alone fits within max_tokens
            if count_tokens(header_block, self.model_name) >= self.max_tokens - 12:
                header_block = _trim_to_max_tokens(header_block, max(64, self.max_tokens // 2), self.model_name)

            base_meta: dict[str, Any] = {
                "heading_path": heading_path,
                "unit_ids": linked_unit_ids,
                "table_title": table_title,
                "detected_unit": detected_unit,
                "attachment_filename": attachment_filename,
                "total_rows": len(rows),
                "logical_table_id": str(tbl_logical_id) if tbl_logical_id else None,
                "segment_order": tbl.get("segment_order"),
            }

            if not rows:
                tok_cnt = count_tokens(header_block, self.model_name)
                chunks.append(
                    ChunkRecord(
                        thread_id=thread_id,
                        source_id=source_id,
                        physical_page_num=pnum,
                        chunk_type="table_row_group",
                        parent_table_id=table_id,
                        logical_table_id=tbl_logical_id,
                        token_count=tok_cnt,
                        content_text=header_block,
                        extraction_run_id=tbl_run_id,
                        metadata_json={
                            **base_meta,
                            "row_start": 0,
                            "row_end": 0,
                        },
                    )
                )
                continue

            current_rows: list[str] = []
            group_start = 0

            def _flush_group(end_idx: int) -> None:
                if not current_rows:
                    return
                content = header_block + "\n" + "\n".join(current_rows)
                tok_cnt = count_tokens(content, self.model_name)
                chunks.append(
                    ChunkRecord(
                        thread_id=thread_id,
                        source_id=source_id,
                        physical_page_num=pnum,
                        chunk_type="table_row_group",
                        parent_table_id=table_id,
                        logical_table_id=tbl_logical_id,
                        token_count=tok_cnt,
                        content_text=content,
                        extraction_run_id=tbl_run_id,
                        metadata_json={
                            **base_meta,
                            "row_start": group_start,
                            "row_end": end_idx,
                        },
                    )
                )

            for r_idx, row in enumerate(rows):
                row_md = _format_row_markdown([str(c or "") for c in row], col_count)
                candidate = header_block + "\n" + "\n".join([*current_rows, row_md])
                if count_tokens(candidate, self.model_name) <= self.max_tokens:
                    current_rows.append(row_md)
                    continue

                if current_rows:
                    _flush_group(r_idx - 1)
                    current_rows = []
                    group_start = r_idx

                # Check if this single row fits with the header; if too wide, split safely
                single_candidate = header_block + "\n" + row_md
                if count_tokens(single_candidate, self.model_name) <= self.max_tokens:
                    current_rows = [row_md]
                else:
                    for piece in split_text_token_safe(
                        row_md,
                        max_tokens=self.max_tokens,
                        overlap_tokens=20,
                        prefix=header_block + "\n",
                        model_name=self.model_name,
                    ):
                        chunks.append(
                            ChunkRecord(
                                thread_id=thread_id,
                                source_id=source_id,
                                physical_page_num=pnum,
                                chunk_type="table_row_group",
                                parent_table_id=table_id,
                                logical_table_id=tbl_logical_id,
                                token_count=count_tokens(piece, self.model_name),
                                content_text=piece,
                                extraction_run_id=tbl_run_id,
                                metadata_json={
                                    **base_meta,
                                    "row_start": r_idx,
                                    "row_end": r_idx,
                                },
                            )
                        )
                    group_start = r_idx + 1

            if current_rows:
                _flush_group(len(rows) - 1)

        return chunks

    def chunk_email_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        thread_id: UUID,
    ) -> list[ChunkRecord]:
        """Chunk email_messages with thread_id set and source_id=NULL."""
        chunks: list[ChunkRecord] = []
        for msg in messages:
            seq = msg.get("sequence_num")
            sender = str(msg.get("sender") or "")
            subject = str(msg.get("subject") or "")
            sent_at = msg.get("sent_at_utc")
            sent_str = sent_at.isoformat() if hasattr(sent_at, "isoformat") else str(sent_at or "")
            body = re.sub(r"\n{3,}", "\n\n", str(msg.get("body_text") or "").strip())
            if not body:
                continue

            header = (
                f"[Email #{seq} | From: {sender} | UTC: {sent_str} | Subject: {subject}]\n"
            )
            for piece in split_text_token_safe(
                body,
                max_tokens=self.max_tokens,
                overlap_tokens=self.prose_overlap_tokens,
                prefix=header,
                model_name=self.model_name,
            ):
                chunks.append(
                    ChunkRecord(
                        thread_id=thread_id,
                        source_id=None,
                        physical_page_num=None,
                        chunk_type="email_message",
                        parent_table_id=None,
                        token_count=count_tokens(piece, self.model_name),
                        content_text=piece,
                        metadata_json={
                            "message_id": str(msg.get("message_id", "")),
                            "rfc_message_id": msg.get("rfc_message_id"),
                            "sequence_num": seq,
                            "sender": sender,
                            "sent_at_utc": sent_str,
                        },
                    )
                )
        return chunks
