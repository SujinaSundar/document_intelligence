"""PostgreSQL connection and schema initialization helpers."""

from __future__ import annotations

from pathlib import Path
import psycopg
from psycopg.rows import dict_row

from src.config import Settings, get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def get_connection(settings: Settings | None = None) -> psycopg.Connection:
    """Open a synchronous PostgreSQL connection with dict rows."""
    cfg = settings or get_settings()
    return psycopg.connect(cfg.effective_database_url, row_factory=dict_row)


def apply_schema(
    conn: psycopg.Connection | None = None,
    settings: Settings | None = None,
) -> None:
    """Apply src/db/schema.sql idempotently to the target PostgreSQL database."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    if conn is not None:
        conn.execute(sql)
        conn.commit()
        return

    with get_connection(settings) as owned_conn:
        owned_conn.execute(sql)
        owned_conn.commit()
