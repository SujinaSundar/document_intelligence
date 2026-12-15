"""Stage timing and AI call telemetry logging."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterator
from uuid import UUID

import psycopg
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Per-1M-token USD pricing for cloud LLM providers (local providers default to $0.00).
MODEL_PRICING_PER_1M: dict[str, tuple[Decimal, Decimal]] = {
    "gemini-3.5-flash-lite": (Decimal("0.10"), Decimal("0.40")),
    "gemini-2.5-flash-lite": (Decimal("0.10"), Decimal("0.40")),
    "gemini-2.5-flash": (Decimal("0.30"), Decimal("2.50")),
    "gemini-2.5-pro": (Decimal("1.25"), Decimal("10.00")),
    "prebuilt-layout": (Decimal("10.00"), Decimal("0.00")),
    "qwen2.5vl:7b": (Decimal("0.0"), Decimal("0.0")),
    "BAAI/bge-base-en-v1.5": (Decimal("0.0"), Decimal("0.0")),
    "BAAI/bge-reranker-base": (Decimal("0.0"), Decimal("0.0")),
    "pymupdf": (Decimal("0.0"), Decimal("0.0")),
    "clamd": (Decimal("0.0"), Decimal("0.0")),
}


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> Decimal:
    """Estimate USD cost for a single AI or tool call."""
    if provider.lower() in {"local", "ollama", "clamav", "pymupdf", "docling"}:
        return Decimal("0.000000")
    normalized = model.strip()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(normalized, (Decimal("0.0"), Decimal("0.0")))
    cost = (
        (Decimal(input_tokens) * in_rate) + (Decimal(output_tokens) * out_rate)
    ) / Decimal("1000000")
    return cost.quantize(Decimal("0.000001"))


class AICallEvent(BaseModel):
    """Structured record destined for the ai_call_logs table."""

    source_id: UUID | None = None
    stage: str
    provider: str
    model: str
    call_count: int = Field(default=1, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    estimated_cost_usd: Decimal = Decimal("0.000000")


@dataclass
class StageTiming:
    """Measured latency for a pipeline stage."""

    stage: str
    latency_ms: int
    metadata: dict[str, object] = field(default_factory=dict)


class StageTimer:
    """Context manager to measure elapsed wall-clock latency in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.latency_ms: int = 0

    def __enter__(self) -> StageTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.latency_ms = max(0, int(round((time.perf_counter() - self._start) * 1000)))


class TelemetryLogger:
    """Collects stage timings and AI call logs with optional PostgreSQL persistence."""

    def __init__(self, conn: psycopg.Connection | None = None) -> None:
        self._conn = conn
        self._lock = threading.RLock()
        self._thread_local = threading.local()
        self.events: list[AICallEvent] = []
        self.stage_timings: list[StageTiming] = []

    def bind_connection(self, conn: psycopg.Connection) -> None:
        """Attach an open PostgreSQL connection for direct persistence."""
        with self._lock:
            self._conn = conn

    @contextmanager
    def capture_current_thread(self) -> Iterator[list[AICallEvent]]:
        """Buffer telemetry events emitted on this worker thread instead of touching self._conn."""
        buf: list[AICallEvent] = []
        prev = getattr(self._thread_local, "capture_buf", None)
        self._thread_local.capture_buf = buf
        try:
            yield buf
        finally:
            self._thread_local.capture_buf = prev

    def log_call(
        self,
        *,
        stage: str,
        provider: str,
        model: str,
        source_id: UUID | None = None,
        call_count: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: int = 0,
        estimated_cost_usd: Decimal | None = None,
        conn: psycopg.Connection | None = None,
    ) -> AICallEvent:
        """Record an AI or stage call event in memory and persist if connected."""
        cost = (
            estimated_cost_usd
            if estimated_cost_usd is not None
            else estimate_cost_usd(provider, model, input_tokens, output_tokens)
        )
        event = AICallEvent(
            source_id=source_id,
            stage=stage,
            provider=provider,
            model=model,
            call_count=call_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )
        capture_buf = getattr(self._thread_local, "capture_buf", None)
        if capture_buf is not None and conn is None:
            capture_buf.append(event)
            return event
        with self._lock:
            self.events.append(event)
            target_conn = conn or self._conn
            if target_conn is not None:
                self._persist_event(target_conn, event)
        logger.debug(
            "telemetry stage=%s provider=%s model=%s latency_ms=%d tokens=%d/%d cost=%s",
            stage,
            provider,
            model,
            latency_ms,
            input_tokens,
            output_tokens,
            cost,
        )
        return event

    def record_event(
        self,
        event: AICallEvent,
        *,
        conn: psycopg.Connection | None = None,
    ) -> None:
        """Record and persist a pre-built AICallEvent safely on the coordinator connection."""
        with self._lock:
            self.events.append(event)
            target_conn = conn or self._conn
            if target_conn is not None:
                self._persist_event(target_conn, event)

    @contextmanager
    def measure_stage(
        self,
        *,
        stage: str,
        provider: str = "local",
        model: str = "pipeline",
        source_id: UUID | None = None,
        persist_event: bool = False,
        conn: psycopg.Connection | None = None,
    ) -> Iterator[StageTimer]:
        """Measure stage latency and optionally log a zero-token stage record."""
        timer = StageTimer()
        with timer:
            yield timer
        self.stage_timings.append(StageTiming(stage=stage, latency_ms=timer.latency_ms))
        if persist_event:
            self.log_call(
                stage=stage,
                provider=provider,
                model=model,
                source_id=source_id,
                call_count=0,
                latency_ms=timer.latency_ms,
                conn=conn,
            )

    def flush(self, conn: psycopg.Connection | None = None) -> int:
        """Persist any buffered events if not already persisted."""
        target_conn = conn or self._conn
        if target_conn is None:
            return 0
        count = 0
        for event in self.events:
            self._persist_event(target_conn, event)
            count += 1
        return count

    @staticmethod
    def _persist_event(conn: psycopg.Connection, event: AICallEvent) -> None:
        conn.execute(
            """
            INSERT INTO ai_call_logs (
                source_id, stage, provider, model, call_count,
                input_tokens, output_tokens, latency_ms, estimated_cost_usd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                str(event.source_id) if event.source_id else None,
                event.stage,
                event.provider,
                event.model,
                event.call_count,
                event.input_tokens,
                event.output_tokens,
                event.latency_ms,
                event.estimated_cost_usd,
            ),
        )
