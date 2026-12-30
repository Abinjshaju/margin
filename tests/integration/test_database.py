"""Integration tests for database connections and migrations."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from margin.storage import database


def test_migrations_run_once_when_two_processes_start_together(
    test_database_url: str,
) -> None:
    async def _run_worker() -> list[str]:
        pool = await database.open_database(test_database_url)
        try:
            return await database.migrate(pool)
        finally:
            await pool.close()

    async def _both() -> tuple[list[str], list[str]]:
        first, second = await asyncio.gather(_run_worker(), _run_worker())
        return first, second

    first, second = asyncio.run(_both())
    applied = first + second
    assert applied == ["0001_libraries.sql"]


def test_changed_migration_file_is_refused(
    test_database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _setup() -> None:
        pool = await database.open_database(test_database_url)
        try:
            await database.migrate(pool)
        finally:
            await pool.close()

    asyncio.run(_setup())

    tampered = tmp_path / "0001_libraries.sql"
    tampered.write_text("SELECT 1;\n", encoding="utf-8")
    monkeypatch.setattr(database, "MIGRATIONS_DIR", tmp_path)

    async def _run_tampered() -> None:
        pool = await database.open_database(test_database_url)
        try:
            await database.migrate(pool)
        finally:
            await pool.close()

    with pytest.raises(RuntimeError, match="checksum"):
        asyncio.run(_run_tampered())
