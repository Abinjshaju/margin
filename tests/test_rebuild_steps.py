"""Rebuild steps whose behaviour shows without a database."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from margin import startup
from margin.reporting import noop_report
from margin.services.search import rebuild
from margin.settings import Settings


def test_services_and_storage_import_nothing_from_the_layers_above() -> None:
    package = Path(rebuild.__file__).parents[2]
    offenders = [
        f"{path.relative_to(package)}: {node.module}"
        for layer in ("services", "storage")
        for path in (package / layer).rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith(("margin.imports", "margin.cli", "margin.api"))
    ]

    assert offenders == []


def test_the_index_commands_open_the_engine_without_checking_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closing = SimpleNamespace(close=AsyncMock())
    migrate = AsyncMock()
    ensure_collection = AsyncMock(side_effect=RuntimeError("Index profile mismatch"))
    monkeypatch.setattr(startup, "open_database", AsyncMock(return_value=closing))
    monkeypatch.setattr(startup, "AsyncQdrantClient", lambda **_kwargs: closing)
    monkeypatch.setattr(startup, "migrate", migrate)
    monkeypatch.setattr(startup, "ensure_collection", ensure_collection)
    settings = dataclasses.replace(Settings.from_env(), database_url="postgresql://localhost/m")

    async def open_it() -> None:
        async with startup.open_engine(settings, check_model=False):
            pass

    asyncio.run(open_it())

    assert migrate.await_count == 1
    assert ensure_collection.await_count == 0


class _Scroll:
    async def scroll(self, **_kwargs: object) -> tuple[list[SimpleNamespace], None]:
        return [SimpleNamespace(payload={"version_id": str(uuid4())})], None


def test_a_database_timeout_during_clean_up_is_not_reported_as_a_search_index_outage() -> None:
    async def fetch(*_args: object) -> list[object]:
        raise TimeoutError("database")

    engine = SimpleNamespace(pool=SimpleNamespace(fetch=fetch))
    build = rebuild._Build(engine, _Scroll(), SimpleNamespace(), "c_1", noop_report)

    with pytest.raises(TimeoutError):
        asyncio.run(rebuild._remove_stale_versions(build))


def test_a_failed_unlock_does_not_replace_the_rebuild_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[object] = []

    class LockConn:
        async def fetchval(self, *_args: object) -> bool:
            return True

        async def execute(self, *_args: object) -> None:
            raise ConnectionResetError("lock connection dropped")

    class Pool:
        async def acquire(self) -> LockConn:
            return LockConn()

        async def release(self, conn: LockConn) -> None:
            released.append(conn)

    async def fail(*_args: object) -> None:
        raise RuntimeError("the real error")

    monkeypatch.setattr(rebuild, "_rebuild", fail)

    with pytest.raises(RuntimeError, match="the real error"):
        asyncio.run(rebuild.rebuild_index(SimpleNamespace(pool=Pool())))
    assert len(released) == 1
