"""The sweep carries on past one bad file and gives up a step when Qdrant is away."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from margin.errors import ServiceUnavailable
from margin.imports import sweep as sweep_mod


class _Conn:
    def transaction(self) -> _Transaction:
        return _Transaction()

    async def fetchrow(self, *_args):
        return None

    async def fetchval(self, query: str, *_args):
        return True if "pg_try_advisory" in query else None

    async def execute(self, *_args):
        return None


class _Transaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Pool:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.conn = _Conn()

    async def fetch(self, *_args):
        return self.rows

    @contextlib.asynccontextmanager
    async def acquire(self) -> AsyncIterator[_Conn]:
        yield self.conn


def _stale(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stale")
    old = time.time() - 7200
    os.utime(path, (old, old))
    return path


def _fail_first_unlink(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Make whichever file is removed first impossible to remove."""
    refused: list[Path] = []
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if not refused:
            refused.append(self)
            raise PermissionError("not yours")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    return refused


def test_a_temporary_file_that_cannot_be_removed_does_not_end_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep_mod.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    files = [_stale(tmp_path / "staging" / f"{n}.part") for n in range(3)]
    refused = _fail_first_unlink(monkeypatch)

    asyncio.run(sweep_mod._sweep_old_staged_files(tmp_path, time.time() - 3600))

    assert [path for path in files if path.exists()] == refused


def test_a_temporary_file_that_cannot_be_read_does_not_end_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_dir = tmp_path / "tmp"
    monkeypatch.setattr(sweep_mod.tempfile, "gettempdir", lambda: str(temp_dir))
    staged = [_stale(tmp_path / "staging" / name) for name in ("bad.part", "good.part")]
    temporary = [_stale(temp_dir / f"margin-read-{name}.jsonl") for name in ("bad", "good")]
    library = tmp_path / "libraries" / str(uuid4())
    bad_version, good_version = str(uuid4()), str(uuid4())
    for name in (bad_version, good_version):
        _stale(library / name)
    real_is_file = Path.is_file
    unreadable = {staged[0].name, temporary[0].name, bad_version}

    def is_file(self: Path) -> bool:
        if self.name in unreadable:
            raise PermissionError("not yours")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    cutoff = time.time() - 3600

    assert sorted(sweep_mod._scan_old_staged_files(tmp_path, cutoff)) == sorted(
        [staged[1], temporary[1]]
    )
    found = sweep_mod._scan_old_library_files(tmp_path, cutoff)
    assert [path.name for path, _, _ in found] == [good_version]


def test_an_orphan_file_that_cannot_be_removed_does_not_end_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "libraries" / str(uuid4())
    files = [_stale(library / str(uuid4())) for _ in range(3)]
    refused = _fail_first_unlink(monkeypatch)
    engine = SimpleNamespace(pool=_Pool([]), files=SimpleNamespace(root=tmp_path))

    asyncio.run(sweep_mod._sweep_orphan_library_files(engine, time.time() - 3600))

    assert [path for path in files if path.exists()] == refused


@pytest.mark.parametrize(
    "step", [sweep_mod._purge_superseded_indexes, sweep_mod._delete_expired_superseded_versions]
)
def test_a_step_stops_at_the_first_qdrant_outage(step) -> None:
    rows = [
        {
            "version_id": uuid4(),
            "document_id": uuid4(),
            "library_id": uuid4(),
            "index_purged": False,
        }
        for _ in range(3)
    ]
    calls = 0

    async def remove(*_args: object) -> None:
        nonlocal calls
        calls += 1
        raise ServiceUnavailable("qdrant down")

    engine = SimpleNamespace(pool=_Pool(rows), writer=SimpleNamespace(remove=remove))
    sweep_mod._failed_versions_until.clear()

    asyncio.run(step(engine))

    assert calls == 1
