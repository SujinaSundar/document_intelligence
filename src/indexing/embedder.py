"""R05: Batched local BAAI/bge-base-en-v1.5 embedder with index_metadata space lock."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Iterable
from uuid import UUID

import psycopg
from fastembed import TextEmbedding

from src.config import Settings, get_settings
from src.indexing.chunker import ChunkRecord
from src.telemetry import StageTimer, TelemetryLogger


class IndexMetadataMismatchError(RuntimeError):
    """Raised when attempting to mix incompatible embedding models or dimensions in pgvector."""


@lru_cache(maxsize=4)
def _get_fastembed_model(model_name: str, onnx_threads: int | None = None) -> TextEmbedding:
    if onnx_threads and onnx_threads > 0:
        return TextEmbedding(model_name=model_name, threads=onnx_threads)
    return TextEmbedding(model_name=model_name)


def _format_pgvector(vec: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [v / norm for v in vec]


def ensure_index_metadata_lock(
    conn: psycopg.Connection,
    embedding_model: str,
    embedding_dim: int,
) -> None:
    """Enforce the single-row index_metadata lock before writing any vectors."""
    row = conn.execute(
        "SELECT embedding_model, embedding_dim FROM index_metadata WHERE id = 1"
    ).fetchone()
    if row is None:
        conn.execute(
            """
            INSERT INTO index_metadata (id, embedding_model, embedding_dim)
            VALUES (1, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (embedding_model, embedding_dim),
        )
        row = conn.execute(
            "SELECT embedding_model, embedding_dim FROM index_metadata WHERE id = 1"
        ).fetchone()

    assert row is not None
    if row["embedding_model"] != embedding_model or int(row["embedding_dim"]) != int(embedding_dim):
        raise IndexMetadataMismatchError(
            f"index_metadata lock violation: index is locked to "
            f"({row['embedding_model']}, dim={row['embedding_dim']}), "
            f"attempted ({embedding_model}, dim={embedding_dim})"
        )


class BGEEmbedder:
    """Generates batched local CPU embeddings and populates chunks (embedding + tsv + pg_trgm)."""

    def __init__(
        self,
        settings: Settings | None = None,
        telemetry: TelemetryLogger | None = None,
        *,
        model_name: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.telemetry = telemetry
        self.model_name = model_name or self.settings.embedding_model
        self.embedding_dim = embedding_dim if embedding_dim is not None else self.settings.embedding_dim

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        source_id: UUID | None = None,
        conn: psycopg.Connection | None = None,
    ) -> list[list[float]]:
        """Compute L2-normalized local CPU embeddings in batches."""
        if not texts:
            return []

        eff_batch = batch_size if batch_size is not None else self.settings.embed_batch_size
        onnx_threads = self.settings.embed_onnx_threads if self.settings.embed_onnx_threads > 0 else None
        timer = StageTimer()
        with timer:
            model = _get_fastembed_model(self.model_name, onnx_threads)
            vectors = [
                _l2_normalize([float(x) for x in vec])
                for vec in model.embed(texts, batch_size=eff_batch)
            ]

        if vectors and len(vectors[0]) != self.embedding_dim:
            raise IndexMetadataMismatchError(
                f"Embedding dimension mismatch for {self.model_name}: "
                f"expected {self.embedding_dim}, got {len(vectors[0])}"
            )

        if self.telemetry is not None:
            self.telemetry.log_call(
                stage="embed_chunks",
                provider="local",
                model=self.model_name,
                source_id=source_id,
                call_count=len(texts),
                latency_ms=timer.latency_ms,
                conn=conn,
            )
        return vectors

    def embed_query(self, query_text: str) -> list[float]:
        """Embed a single retrieval query using BGE query instruction prefix when appropriate."""
        model = _get_fastembed_model(self.model_name)
        if hasattr(model, "query_embed"):
            vecs = list(model.query_embed([query_text]))
        else:
            vecs = list(model.embed([query_text]))
        vec = _l2_normalize([float(x) for x in vecs[0]])
        if len(vec) != self.embedding_dim:
            raise IndexMetadataMismatchError(
                f"Query embedding dimension mismatch: expected {self.embedding_dim}, got {len(vec)}"
            )
        return vec

    def index_chunks(
        self,
        conn: psycopg.Connection,
        chunks: list[ChunkRecord],
        *,
        source_id: UUID | None = None,
        thread_id: UUID | None = None,
        replace_existing: bool = True,
        batch_size: int | None = None,
    ) -> list[UUID]:
        """Check index_metadata lock, compute batched embeddings, and upsert chunks into PostgreSQL."""
        ensure_index_metadata_lock(conn, self.model_name, self.embedding_dim)

        if replace_existing:
            if source_id is not None:
                conn.execute("DELETE FROM chunks WHERE source_id = %s", (str(source_id),))
            elif thread_id is not None:
                conn.execute(
                    "DELETE FROM chunks WHERE thread_id = %s AND source_id IS NULL",
                    (str(thread_id),),
                )

        if not chunks:
            return []

        vectors = self.embed_texts(
            [c.content_text for c in chunks],
            batch_size=batch_size,
            source_id=source_id,
            conn=conn,
        )

        inserted_ids: list[UUID] = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            if chunk.token_count > 420:
                raise ValueError(
                    f"Chunk {chunk.chunk_id} exceeds 420-token safety cap ({chunk.token_count})"
                )
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, thread_id, source_id, physical_page_num, chunk_type,
                    parent_table_id, logical_table_id, token_count, content_text, tsv, embedding,
                    extraction_run_id, metadata_json
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, to_tsvector('english', %s), %s::vector,
                    %s, %s::jsonb
                )
                """,
                (
                    str(chunk.chunk_id),
                    str(chunk.thread_id) if chunk.thread_id else (str(thread_id) if thread_id else None),
                    str(chunk.source_id) if chunk.source_id else (str(source_id) if source_id else None),
                    chunk.physical_page_num,
                    chunk.chunk_type,
                    str(chunk.parent_table_id) if chunk.parent_table_id else None,
                    str(chunk.logical_table_id) if chunk.logical_table_id else None,
                    chunk.token_count,
                    chunk.content_text,
                    chunk.content_text,
                    _format_pgvector(vec),
                    str(chunk.extraction_run_id) if chunk.extraction_run_id else None,
                    json.dumps(chunk.metadata_json),
                ),
            )
            inserted_ids.append(chunk.chunk_id)

        if source_id is not None:
            conn.execute(
                """
                UPDATE sources
                SET status = CASE
                    WHEN status IN ('quarantined', 'failed') THEN status
                    ELSE 'indexed'
                END
                WHERE source_id = %s
                """,
                (str(source_id),),
            )

        return inserted_ids
