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
    token_count: int = Field(ge=0, le=420)
    content_text: str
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
    ids = tok.encode(text, add_special_tokens=False).ids
    # Reserve 2 tokens for [CLS]/[SEP]
    budget = max(1, max_tokens - 2)
    if len(ids) > budget:
        ids = ids[:budget]
    candidate = tok.decode(ids, skip_special_tokens=True).strip()
    while candidate and count_tokens(candidate, model_name) > max_tokens and len(ids) > 1:
        ids = ids[: max(1, len(ids) - 4)]
        candidate = tok.decode(ids, skip_special_tokens=True).strip()
    return candidate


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
    body_ids = tok.encode(cleaned, add_special_tokens=False).ids
    step = max(1, body_budget - safe_overlap)

    chunks: list[str] = []
    start = 0
    while start < len(body_ids):
        end = min(len(body_ids), start + body_budget)
        window_text = tok.decode(body_ids[start:end], skip_special_tokens=True).strip()
        piece = f"{prefix}{window_text}".strip() if prefix else window_text
        if count_tokens(piece, model_name) > max_tokens:
            piece = _trim_to_max_tokens(piece, max_tokens, model_name)
        if piece:
            chunks.append(piece)
        if end >= len(body_ids):
            break
        start += step

    return chunks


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

        for pnum in sorted(by_page):
            page_units = by_page[pnum]
            prose_groups: list[tuple[str | None, list[str], list[str]]] = []
            figure_units: list[dict[str, Any]] = []

            for u in page_units:
                utype = str(u.get("unit_type", "text"))
                content = str(u.get("content_text") or "").strip()
                if not content:
                    continue
                if utype in {"figure", "chart"}:
                    figure_units.append(u)
                    continue
                heading_path = u.get("heading_path")
                if prose_groups and prose_groups[-1][0] == heading_path:
                    prose_groups[-1][1].append(content)
                    prose_groups[-1][2].append(str(u.get("unit_id", "")))
                else:
                    prose_groups.append((heading_path, [content], [str(u.get("unit_id", ""))]))

            # 1. Prose chunks grouped by heading hierarchy with ~50-token overlap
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
                            metadata_json={
                                "heading_path": heading_path,
                                "attachment_filename": attachment_filename,
                                "unit_ids": [uid for uid in unit_ids if uid],
                            },
                        )
                    )

            # 2. Figure / chart chunks
            for fig in figure_units:
                heading_path = fig.get("heading_path")
                prefix = f"[Figure | Section: {heading_path}]\n" if heading_path else "[Figure]\n"
                for piece in split_text_token_safe(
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
    ) -> list[ChunkRecord]:
        """Index structured_tables as header-repeating row-group sub-chunks linked to parent_table_id."""
        chunks: list[ChunkRecord] = []

        for tbl in tables:
            table_id = UUID(str(tbl["table_id"]))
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

            norm_headers = [
                str(headers[i] if i < len(headers) else f"col_{i + 1}")
                for i in range(col_count)
            ]
            title_parts: list[str] = []
            if table_title:
                title_parts.append(f"Table: {table_title}")
            if detected_unit:
                title_parts.append(f"Unit: {detected_unit}")
            title_line = ("[" + " | ".join(title_parts) + "]\n") if title_parts else ""

            header_md = _format_row_markdown(norm_headers, col_count)
            sep_md = "| " + " | ".join(["---"] * col_count) + " |"
            header_block = f"{title_line}{header_md}\n{sep_md}"

            # Ensure even header_block alone fits within max_tokens
            if count_tokens(header_block, self.model_name) >= self.max_tokens - 12:
                header_block = _trim_to_max_tokens(header_block, max(64, self.max_tokens // 2), self.model_name)

            if not rows:
                tok_cnt = count_tokens(header_block, self.model_name)
                chunks.append(
                    ChunkRecord(
                        thread_id=thread_id,
                        source_id=source_id,
                        physical_page_num=pnum,
                        chunk_type="table_row_group",
                        parent_table_id=table_id,
                        token_count=tok_cnt,
                        content_text=header_block,
                        metadata_json={
                            "table_title": table_title,
                            "detected_unit": detected_unit,
                            "attachment_filename": attachment_filename,
                            "row_start": 0,
                            "row_end": 0,
                            "total_rows": 0,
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
                        token_count=tok_cnt,
                        content_text=content,
                        metadata_json={
                            "table_title": table_title,
                            "detected_unit": detected_unit,
                            "attachment_filename": attachment_filename,
                            "row_start": group_start,
                            "row_end": end_idx,
                            "total_rows": len(rows),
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
                                token_count=count_tokens(piece, self.model_name),
                                content_text=piece,
                                metadata_json={
                                    "table_title": table_title,
                                    "detected_unit": detected_unit,
                                    "attachment_filename": attachment_filename,
                                    "row_start": r_idx,
                                    "row_end": r_idx,
                                    "total_rows": len(rows),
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
