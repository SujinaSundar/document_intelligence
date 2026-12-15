"""PostgreSQL connection pooling, direct connections, and additive migration runner."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.config import Settings, get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
MIGRATIONS_DIR = Path(__file__).with_name("migrations")

_POOL_LOCK = threading.Lock()
_POOLS: dict[str, ConnectionPool] = {}


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    """Return a cached, thread-safe psycopg_pool.ConnectionPool for the effective DSN."""
    cfg = settings or get_settings()
    dsn = cfg.effective_database_url
    with _POOL_LOCK:
        pool = _POOLS.get(dsn)
        if pool is None or pool.closed:
            pool = ConnectionPool(
                conninfo=dsn,
                min_size=cfg.db_pool_min_size,
                max_size=max(cfg.db_pool_min_size, cfg.db_pool_max_size),
                kwargs={"row_factory": dict_row},
                check=ConnectionPool.check_connection,
                open=True,
            )
            _POOLS[dsn] = pool
        return pool


@contextmanager
def pooled_connection(settings: Settings | None = None) -> Iterator[psycopg.Connection]:
    """Check out a health-checked connection from the pool and return it cleanly on exit."""
    pool = get_pool(settings)
    with pool.connection() as conn:
        yield conn


def close_pools() -> None:
    """Close all cached PostgreSQL connection pools cleanly on shutdown."""
    with _POOL_LOCK:
        for pool in list(_POOLS.values()):
            try:
                if not pool.closed:
                    pool.close()
            except Exception:
                pass
        _POOLS.clear()


def get_connection(settings: Settings | None = None) -> psycopg.Connection:
    """Open a synchronous PostgreSQL connection with dict rows (direct socket for CLI/reconnect tests)."""
    cfg = settings or get_settings()
    return psycopg.connect(cfg.effective_database_url, row_factory=dict_row)


def apply_migrations(
    conn: psycopg.Connection | None = None,
    settings: Settings | None = None,
) -> list[str]:
    """Apply pending numbered SQL migrations in src/db/migrations/*.sql in lexical order."""
    if not MIGRATIONS_DIR.exists():
        return []
    migration_files = sorted(
        p for p in MIGRATIONS_DIR.glob("*.sql") if p.is_file()
    )
    if not migration_files:
        return []

    def _run(target_conn: psycopg.Connection) -> list[str]:
        target_conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        applied_rows = target_conn.execute(
            "SELECT version FROM schema_migrations"
        ).fetchall()
        applied = {str(r["version"]) for r in applied_rows}
        newly_applied: list[str] = []
        for path in migration_files:
            version = path.stem
            if version in applied:
                continue
            sql = path.read_text(encoding="utf-8")
            target_conn.execute(sql)
            target_conn.execute(
                "INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT (version) DO NOTHING",
                (version,),
            )
            newly_applied.append(version)
        target_conn.commit()
        return newly_applied

    if conn is not None:
        return _run(conn)

    with get_connection(settings) as owned_conn:
        return _run(owned_conn)


def apply_schema(
    conn: psycopg.Connection | None = None,
    settings: Settings | None = None,
) -> None:
    """Apply src/db/schema.sql and any pending additive migrations idempotently under an advisory lock."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")

    def _apply(target_conn: psycopg.Connection) -> None:
        target_conn.execute("SELECT pg_advisory_xact_lock(72839104)")
        target_conn.execute(sql)
        apply_migrations(conn=target_conn, settings=settings)

    if conn is not None:
        _apply(conn)
        return

    with get_connection(settings) as owned_conn:
        _apply(owned_conn)
