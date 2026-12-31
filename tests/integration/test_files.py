"""Unit tests for FileStore staging, fsynced promotion, and path isolation."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import pytest

from margin.errors import NotFound, TooLarge
from margin.storage import files as files_module
from margin.storage.files import FileStore


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


def test_file_names_from_users_never_reach_the_path(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    lib_id = uuid4()
    ver_id = uuid4()

    staged = asyncio.run(store.stage(_chunks(b"%PDF-1.4 ", b"body"), max_bytes=1024))
    assert staged.size == len(b"%PDF-1.4 body")
    assert len(staged.sha256) == 32
    assert staged.path.parent == tmp_path / "staging"

    kept = asyncio.run(store.keep(staged, lib_id, ver_id))
    assert kept == tmp_path / "libraries" / str(lib_id) / str(ver_id)
    assert not staged.path.exists()
    assert store.open(lib_id, ver_id) == kept
    assert kept.read_bytes() == b"%PDF-1.4 body"

    asyncio.run(store.delete(lib_id, ver_id))
    with pytest.raises(NotFound):
        store.open(lib_id, ver_id)


def test_oversized_upload_leaves_no_file(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    with pytest.raises(TooLarge):
        asyncio.run(store.stage(_chunks(b"12345", b"67890"), max_bytes=8))
    staging_files = list((tmp_path / "staging").glob("*"))
    assert staging_files == []


def test_discard_removes_staged_file(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    staged = asyncio.run(store.stage(_chunks(b"hello"), max_bytes=100))
    assert staged.path.exists()
    store.discard(staged)
    assert not staged.path.exists()


def test_first_file_of_a_library_syncs_every_new_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[Path] = []
    monkeypatch.setattr(files_module, "_fsync_dir", lambda directory: synced.append(directory))

    root = tmp_path / "files"
    store = FileStore(root)
    lib_id = uuid4()
    ver_id = uuid4()

    staged = asyncio.run(store.stage(_chunks(b"payload"), max_bytes=100))
    target = asyncio.run(store.keep(staged, lib_id, ver_id))

    assert root in synced
    assert root / "libraries" in synced
    assert target.parent in synced
    assert root / "staging" in synced


def test_cancelled_keep_waits_for_thread_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileStore(tmp_path)
    lib_id = uuid4()
    ver_id = uuid4()
    staged = asyncio.run(store.stage(_chunks(b"slow-keep"), max_bytes=100))

    entered = threading.Event()
    orig_keep_sync = store._keep_sync

    def slow_keep(s, lid, vid):
        entered.set()
        time.sleep(0.15)
        return orig_keep_sync(s, lid, vid)

    monkeypatch.setattr(store, "_keep_sync", slow_keep)

    async def _run() -> None:
        task = asyncio.create_task(store.keep(staged, lib_id, ver_id))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await store.delete(lib_id, ver_id)

    asyncio.run(_run())
    lib_files = (
        list((tmp_path / "libraries").rglob("*")) if (tmp_path / "libraries").exists() else []
    )
    assert [p for p in lib_files if p.is_file()] == []
