"""Integration tests for database connections and migrations."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import asyncpg
import pytest

from margin.storage import database


def _with_db_name(url: str, db_name: str) -> str:
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


async def _with_fresh_database(admin_url: str, fn) -> None:
    fresh_db = f"margin_mig_{uuid4().hex[:12]}"
    conn = await asyncpg.connect(admin_url)
    try:
        await conn.execute(f'CREATE DATABASE "{fresh_db}"')
    finally:
        await conn.close()
    try:
        await fn(_with_db_name(admin_url, fresh_db))
    finally:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = $1 AND pid <> pg_backend_pid()",
                fresh_db,
            )
            await conn.execute(f'DROP DATABASE IF EXISTS "{fresh_db}"')
        finally:
            await conn.close()


def test_migrations_run_once_when_two_processes_start_together(
    test_database_url: str,
) -> None:
    expected = sorted(p.name for p in database.MIGRATIONS_DIR.glob("*.sql"))

    async def _run(fresh_url: str) -> None:
        async def _worker() -> list[str]:
            pool = await database.open_database(fresh_url)
            try:
                return await database.migrate(pool)
            finally:
                await pool.close()

        first, second = await asyncio.gather(_worker(), _worker())
        assert first + second == expected

    asyncio.run(_with_fresh_database(test_database_url, _run))


def test_changed_migration_file_is_refused(
    test_database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _setup(fresh_url: str) -> None:
        pool = await database.open_database(fresh_url)
        try:
            await database.migrate(pool)
        finally:
            await pool.close()

        tampered = tmp_path / "0001_libraries.sql"
        tampered.write_text("SELECT 1;\n", encoding="utf-8")
        monkeypatch.setattr(database, "MIGRATIONS_DIR", tmp_path)

        pool = await database.open_database(fresh_url)
        try:
            with pytest.raises(RuntimeError, match="checksum"):
                await database.migrate(pool)
        finally:
            await pool.close()

    asyncio.run(_with_fresh_database(test_database_url, _setup))
