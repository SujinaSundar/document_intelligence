"""Shared pytest fixtures: clean up DB rows created by integration tests without touching user data or index_metadata."""

from __future__ import annotations

import time
from typing import Iterator

import psycopg
import pytest
from psycopg.rows import dict_row

from src.config import Settings


def _open_db(db_url: str, *, retries: int = 1) -> psycopg.Connection | None:
    for attempt in range(retries):
        try:
            return psycopg.connect(db_url, connect_timeout=2, row_factory=dict_row)
        except Exception:
            if attempt + 1 < retries:
                time.sleep(0.5)
    return None


@pytest.fixture(autouse=True)
def _cleanup_test_db_records() -> Iterator[None]:
    """Snapshot existing DB IDs before each test and delete only rows inserted during that test."""
    db_url = Settings().effective_database_url
    pre_threads: list[str] = []
    pre_sources: list[str] = []
    pre_logs: list[str] = []
    db_available = False

    conn = _open_db(db_url, retries=1)
    if conn is not None:
        try:
            has_tables = conn.execute("SELECT to_regclass('public.threads') AS tbl").fetchone()
            if has_tables and has_tables["tbl"] is not None:
                db_available = True
                pre_threads = [
                    str(r["thread_id"])
                    for r in conn.execute("SELECT thread_id FROM threads").fetchall()
                ]
                pre_sources = [
                    str(r["source_id"])
                    for r in conn.execute("SELECT source_id FROM sources").fetchall()
                ]
                pre_logs = [
                    str(r["log_id"])
                    for r in conn.execute("SELECT log_id FROM ai_call_logs").fetchall()
                ]
        finally:
            conn.close()

    try:
        yield
    finally:
        cleanup_conn = _open_db(db_url, retries=4)
        if cleanup_conn is not None:
            try:
                has_tables = cleanup_conn.execute(
                    "SELECT to_regclass('public.threads') AS tbl"
                ).fetchone()
                if has_tables and has_tables["tbl"] is not None:
                    if not db_available:
                        # Tables were created during this test (e.g. fresh schema); remove test rows only.
                        pre_threads = []
                        pre_sources = []
                        pre_logs = []
                    cleanup_conn.execute(
                        "DELETE FROM ai_call_logs WHERE NOT (log_id = ANY(%s::uuid[]))",
                        (pre_logs,),
                    )
                    cleanup_conn.execute(
                        "DELETE FROM sources WHERE NOT (source_id = ANY(%s::uuid[]))",
                        (pre_sources,),
                    )
                    cleanup_conn.execute(
                        "DELETE FROM threads WHERE NOT (thread_id = ANY(%s::uuid[]))",
                        (pre_threads,),
                    )
                    cleanup_conn.commit()
            finally:
                cleanup_conn.close()
