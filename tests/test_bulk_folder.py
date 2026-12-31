"""Folder import and its command against failures that need no database."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import os
import signal
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import pytest

from margin import cli
from margin.cli import importing as cli_importing
from margin.errors import StorageFailed, StorageFull
from margin.imports import bulk
from margin.imports.accept import Accepted
from margin.settings import Settings
from margin.storage import libraries
from margin.storage.files import FileStore

not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")


@pytest.fixture(autouse=True)
def _library(monkeypatch: pytest.MonkeyPatch) -> None:
    async def find(_pool: object, _name: str) -> object:
        return uuid4()

    monkeypatch.setattr(libraries, "find", find)
    monkeypatch.setattr(bulk, "INITIAL_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(bulk, "WAIT_POLL_SECONDS", 0.01)


def _accept_everything(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    accepted: list[str] = []

    async def accept(_engine: object, _scope: object, upload) -> Accepted:
        async for _chunk in upload.chunks:
            pass
        accepted.append(upload.source_id)
        return Accepted(uuid4(), uuid4(), uuid4(), created=True)

    monkeypatch.setattr(bulk, "accept_upload", accept)
    return accepted


def _run(engine: object, folder: Path, **options) -> bulk.BulkResult:
    async def bounded() -> bulk.BulkResult:
        async with asyncio.timeout(10):
            return await bulk.import_folder(engine, "lib", folder, **options)

    return asyncio.run(bounded())


def _folder(tmp_path: Path, **files: str) -> Path:
    folder = tmp_path / "folder"
    folder.mkdir()
    for name, text in files.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return folder


@contextlib.contextmanager
def _mode(path: Path, mode: int) -> Iterator[None]:
    before = path.stat().st_mode
    path.chmod(mode)
    try:
        yield
    finally:
        path.chmod(before)


@not_root
def test_a_data_folder_that_cannot_be_written_ends_the_import(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    engine = SimpleNamespace(pool=None, files=FileStore(data))

    with _mode(data, 0o500), pytest.raises(StorageFailed) as caught:
        _run(engine, _folder(tmp_path, a="one"))

    assert str(tmp_path) not in caught.value.message
    assert (caught.value.status, caught.value.code) == (500, "internal_error")


def test_a_full_disk_ends_the_import_as_storage_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(_self: FileStore) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(FileStore, "_prepare_staging", full)
    engine = SimpleNamespace(pool=None, files=FileStore(tmp_path / "data"))

    with pytest.raises(StorageFull):
        _run(engine, _folder(tmp_path, a="one"))


@not_root
def test_a_folder_and_a_file_that_cannot_be_read_are_counted_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = _accept_everything(monkeypatch)
    folder = _folder(tmp_path, good="fine", locked="secret")
    closed = folder / "closed"
    closed.mkdir()

    with _mode(closed, 0o000), _mode(folder / "locked.txt", 0o000):
        result = _run(SimpleNamespace(pool=None), folder)

    assert accepted == ["good.txt"]
    assert (result.imported, result.failed, result.skipped) == (1, 2, 0)
    assert any(line.startswith("closed: cannot read folder") for line in result.failed_examples)


@pytest.mark.parametrize(
    "error", [RuntimeError("Symlink loop"), OSError(errno.ELOOP, "Too many links")]
)
def test_a_symlink_loop_skips_that_entry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    accepted = _accept_everything(monkeypatch)
    folder = _folder(tmp_path, loop="x", other="y")
    real_resolve = Path.resolve

    def resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.txt":
            raise error
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)

    result = _run(SimpleNamespace(pool=None), folder)

    assert accepted == ["other.txt"]
    assert result.skipped_examples == ("loop.txt: symlink loop",)


def test_a_second_name_in_another_unicode_form_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = _accept_everything(monkeypatch)
    folder = _folder(tmp_path, a="one", b="two")
    # A filesystem that folds the two forms can't hold both, so the walk is given.
    entries = [
        (folder / "a.txt", "cafe\u0301.txt", False),
        (folder / "b.txt", "caf\u00e9.txt", False),
    ]
    monkeypatch.setattr(bulk, "_walk_entries", lambda _root, _on_error: iter(entries))

    result = _run(SimpleNamespace(pool=None), folder)

    assert accepted == ["caf\u00e9.txt"]
    assert (result.imported, result.skipped) == (1, 1)


class _JobsPool:
    """Answers the --wait query: the database is away once, then every job fails."""

    def __init__(self) -> None:
        self.asked: list[int] = []

    async def fetch(self, _query: str, ids: list[object]) -> list[dict[str, object]]:
        self.asked.append(len(ids))
        if len(self.asked) == 1:
            raise asyncpg.InterfaceError("connection is closed")
        return [{"id": i, "state": "failed", "reason": "bad", "source_id": "s"} for i in ids]


def test_wait_survives_a_database_outage_and_asks_in_bounded_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _accept_everything(monkeypatch)
    monkeypatch.setattr(bulk, "WAIT_WINDOW", 2)
    pool = _JobsPool()

    result = _run(SimpleNamespace(pool=pool), _folder(tmp_path, a="1", b="2", c="3"), wait=True)

    assert result.failed == 3
    assert pool.asked == [2, 2, 1]


def test_a_database_outage_while_looking_up_the_library_is_waited_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _accept_everything(monkeypatch)
    answers = iter([asyncpg.InterfaceError("closed"), uuid4()])

    async def find(_pool: object, _name: str) -> object:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(libraries, "find", find)

    assert _run(SimpleNamespace(pool=None), _folder(tmp_path, a="1")).imported == 1


def test_an_interrupted_import_says_that_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _accept_everything(monkeypatch)
    lines: list[str] = []
    stop = asyncio.Event()
    stop.set()

    result = _run(
        SimpleNamespace(pool=None), _folder(tmp_path, a="1"), report=lines.append, stop=stop
    )

    assert result.interrupted
    assert not any(line.startswith("Done") for line in lines)


def test_ctrl_c_exits_130_and_leaves_the_second_one_to_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handlers: list[object] = []

    @contextlib.asynccontextmanager
    async def open_engine(_settings: Settings) -> AsyncIterator[None]:
        yield None

    async def import_folder(*_args, stop: asyncio.Event, **_kwargs) -> bulk.BulkResult:
        os.kill(os.getpid(), signal.SIGINT)
        async with asyncio.timeout(5):
            await stop.wait()
        handlers.extend([signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)])
        return bulk.BulkResult(0, 0, 0, 0, interrupted=True)

    monkeypatch.setattr(cli_importing, "open_engine", open_engine)
    monkeypatch.setattr(cli_importing, "import_folder", import_folder)
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    args = argparse.Namespace(library="lib", folder=".", wait=False)

    try:
        code = asyncio.run(cli_importing.handle_import(args, Settings.from_env()))
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)

    assert code == 130
    assert handlers == [signal.SIG_DFL, signal.SIG_DFL]


def test_a_lost_connection_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def broken(_args: object, _settings: object) -> int:
        raise asyncpg.InterfaceError("connection is closed")

    monkeypatch.setattr(cli, "handle_import", broken)

    assert cli.main(["import", "lib", "."]) == 1
    assert capsys.readouterr().err == "Error: connection is closed\n"
