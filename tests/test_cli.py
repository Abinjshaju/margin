"""Unit tests for Settings, MarginError, and the margin CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from margin import cli
from margin.cli import admin as cli_admin
from margin.errors import (
    Conflict,
    Forbidden,
    InvalidRequest,
    MarginError,
    NotFound,
    Overloaded,
    ServiceUnavailable,
    StorageFull,
    TooLarge,
    Unauthorized,
    UnsupportedType,
)
from margin.settings import Settings
from margin.storage.keys import KeyRecord, NewKey
from margin.storage.libraries import LibraryRecord


def test_settings_from_env_is_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARGIN_DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setenv("MARGIN_PORT", "9000")
    settings = Settings.from_env()
    assert settings.database_url == "postgresql://user:pass@localhost:5432/db"
    assert settings.host == "127.0.0.1"
    assert settings.port == 9000
    with pytest.raises(AttributeError):
        settings.port = 8000  # type: ignore[misc]


def test_margin_error_subclasses_have_expected_statuses() -> None:
    cases = [
        (NotFound("missing"), 404),
        (Conflict("dup"), 409),
        (InvalidRequest("bad"), 400),
        (Unauthorized("auth"), 401),
        (Forbidden("denied"), 403),
        (TooLarge("big"), 413),
        (UnsupportedType("type"), 415),
        (Overloaded("busy"), 429),
        (StorageFull("full"), 507),
        (ServiceUnavailable("down"), 503),
    ]
    for err, expected_status in cases:
        assert isinstance(err, MarginError)
        assert err.status == expected_status
        assert err.code
        assert err.message


def test_cli_serve_starts_uvicorn_without_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, int, bool]] = []

    def fake_run(app_path: str, *, host: str, port: int, reload: bool) -> None:
        calls.append((app_path, host, port, reload))

    monkeypatch.setattr("uvicorn.run", fake_run)
    exit_code = cli.main(["serve"])
    assert exit_code == 0
    assert calls == [("margin.main:app", "127.0.0.1", 8000, False)]


def test_cli_key_create_prints_only_secret_on_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lib_id = uuid4()
    key_id = uuid4()
    fake_pool = SimpleNamespace(close=AsyncMock())

    monkeypatch.setenv("MARGIN_DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.setattr(cli, "open_database", AsyncMock(return_value=fake_pool))
    monkeypatch.setattr(cli, "migrate", AsyncMock(return_value=[]))
    monkeypatch.setattr(cli_admin.libraries, "find", AsyncMock(return_value=lib_id))
    monkeypatch.setattr(
        cli_admin.keys,
        "create",
        AsyncMock(return_value=NewKey(key_id=key_id, secret="margin_secret123")),
    )

    exit_code = cli.main(["key", "create", "docs", "--write"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out == "margin_secret123\n"
    assert str(key_id) in captured.err
    assert "margin_secret123" not in captured.err


def test_cli_list_commands_print_rows_to_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lib_id = uuid4()
    key_id = uuid4()
    fake_pool = SimpleNamespace(close=AsyncMock())
    monkeypatch.setenv("MARGIN_DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.setattr(cli, "open_database", AsyncMock(return_value=fake_pool))
    monkeypatch.setattr(cli, "migrate", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        cli_admin.libraries,
        "list_all",
        AsyncMock(return_value=[LibraryRecord(lib_id, "docs", datetime.now(UTC))]),
    )
    monkeypatch.setattr(cli_admin.libraries, "find", AsyncMock(return_value=lib_id))
    monkeypatch.setattr(
        cli_admin.keys,
        "list_for_library",
        AsyncMock(
            return_value=[KeyRecord(key_id, lib_id, True, ("library",), datetime.now(UTC), None)]
        ),
    )

    assert cli.main(["library", "list"]) == 0
    lib_cap = capsys.readouterr()
    assert lib_cap.out == f"{lib_id}\tdocs\n"
    assert lib_cap.err == ""

    assert cli.main(["key", "list", "docs"]) == 0
    key_cap = capsys.readouterr()
    assert key_cap.out == f"{key_id}\twrite\tactive\tlibrary\n"
    assert key_cap.err == ""


def test_unreachable_database_is_one_clear_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_pw = "super_secret_db_pw_999"
    db_url = f"postgresql://margin:{secret_pw}@127.0.0.1:59999/margin"
    monkeypatch.setenv("MARGIN_DATABASE_URL", db_url)
    monkeypatch.setattr(
        cli,
        "open_database",
        AsyncMock(side_effect=OSError(f"could not connect to {db_url}")),
    )

    exit_code = cli.main(["library", "list"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert len(captured.err.strip().splitlines()) == 1
    assert secret_pw not in captured.err


def test_invalid_setting_is_one_clear_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MARGIN_PORT", "not_an_integer")

    exit_code = cli.main(["serve"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert len(captured.err.strip().splitlines()) == 1
