"""The worker retries a start that can succeed later and ends on one that can't."""

from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg
import pytest

from margin import startup
from margin.cli.worker import run_worker_cli
from margin.settings import Settings


def _settings(url: str = "postgresql://margin:secret_pw@localhost/margin") -> Settings:
    return dataclasses.replace(Settings.from_env(), database_url=url)


def _run(settings: Settings) -> int:
    async def bounded() -> int:
        async with asyncio.timeout(10):
            return await run_worker_cli(settings)

    return asyncio.run(bounded())


def test_unreachable_postgres_is_retried_and_a_wrong_password_ends_the_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    open_database = AsyncMock(
        side_effect=[OSError("refused"), asyncpg.InvalidPasswordError("wrong password")]
    )
    monkeypatch.setattr(startup, "open_database", open_database)

    assert _run(_settings()) == 1

    assert open_database.await_count == 2
    error = capsys.readouterr().err
    assert len(error.strip().splitlines()) == 1
    assert "secret_pw" not in error


def test_an_invalid_database_url_ends_the_worker(capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(_settings("http://localhost/margin")) == 1

    assert "invalid database configuration" in capsys.readouterr().err


def test_a_restart_during_migration_is_retried_and_a_failed_migration_ends_the_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pool = SimpleNamespace(close=AsyncMock())
    client = SimpleNamespace(close=AsyncMock())
    migrate = AsyncMock(
        side_effect=[
            asyncpg.AdminShutdownError("terminating connection"),
            RuntimeError("Migration 0001 checksum mismatch"),
        ]
    )
    monkeypatch.setattr(startup, "open_database", AsyncMock(return_value=pool))
    monkeypatch.setattr(startup, "AsyncQdrantClient", lambda **_kwargs: client)
    monkeypatch.setattr(startup, "migrate", migrate)

    assert _run(_settings()) == 1

    assert migrate.await_count == 2
    assert "checksum mismatch" in capsys.readouterr().err
