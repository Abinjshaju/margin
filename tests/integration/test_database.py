"""Integration tests for database connections, pool bounds, and migrations."""

from __future__ import annotations

import asyncio
import multiprocessing
from pathlib import Path
from typing import Any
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


def _migrate_worker(url: str, barrier: Any, queue: Any) -> None:
    async def _run() -> list[str]:
        pool = await database.open_database(url)
        try:
            return await database.migrate(pool)
        finally:
            await pool.close()

    barrier.wait(timeout=10)
    try:
        applied = asyncio.run(_run())
        queue.put(("ok", applied))
    except BaseException as exc:  # pragma: no cover - surfaced in parent
        queue.put(("err", repr(exc)))


def test_migrations_run_once_when_two_processes_start_together(
    test_database_url: str,
) -> None:
    expected = sorted(p.name for p in database.MIGRATIONS_DIR.glob("*.sql"))

    async def _run(fresh_url: str) -> None:
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        p1 = ctx.Process(target=_migrate_worker, args=(fresh_url, barrier, queue))
        p2 = ctx.Process(target=_migrate_worker, args=(fresh_url, barrier, queue))
        p1.start()
        p2.start()
        p1.join(timeout=15)
        p2.join(timeout=15)
        assert p1.exitcode == 0 and p2.exitcode == 0
        results = [queue.get(timeout=5), queue.get(timeout=5)]
        assert all(status == "ok" for status, _ in results)
        applied = results[0][1] + results[1][1]
        assert applied == expected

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


def test_failed_migration_leaves_nothing_behind(
    test_database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_file = tmp_path / "0001_bad.sql"
    bad_file.write_text(
        "CREATE TABLE partial_ok (id INT PRIMARY KEY); "
        "INSERT INTO schema_migrations (version, checksum) "
        "VALUES ('0001_bad.sql', 'preexisting');",
        encoding="utf-8",
    )
    monkeypatch.setattr(database, "MIGRATIONS_DIR", tmp_path)

    async def _run(fresh_url: str) -> None:
        pool = await database.open_database(fresh_url)
        try:
            with pytest.raises(asyncpg.UniqueViolationError):
                await database.migrate(pool)
            table_exists = await pool.fetchval(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name = 'partial_ok'"
            )
            assert table_exists is None
            mig_row = await pool.fetchval(
                "SELECT 1 FROM schema_migrations WHERE version = '0001_bad.sql'"
            )
            assert mig_row is None
        finally:
            await pool.close()

    asyncio.run(_with_fresh_database(test_database_url, _run))


def test_pool_never_opens_more_than_five_connections(test_database_url: str) -> None:
    async def _run(fresh_url: str) -> None:
        pool = await database.open_database(fresh_url)
        held = []
        try:
            for _ in range(5):
                held.append(await pool.acquire())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(pool.acquire(), timeout=0.2)
            await pool.release(held.pop())
            sixth = await asyncio.wait_for(pool.acquire(), timeout=1.0)
            held.append(sixth)
        finally:
            for conn in held:
                await pool.release(conn)
            await pool.close()

    asyncio.run(_with_fresh_database(test_database_url, _run))
