"""Unit tests for FileStore staging, fsynced promotion, and path isolation."""

from __future__ import annotations

import asyncio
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

    kept = store.keep(staged, lib_id, ver_id)
    assert kept == tmp_path / "libraries" / str(lib_id) / str(ver_id)
    assert not staged.path.exists()
    assert store.open(lib_id, ver_id) == kept
    assert kept.read_bytes() == b"%PDF-1.4 body"

    store.delete(lib_id, ver_id)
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
    target = store.keep(staged, lib_id, ver_id)

    assert root in synced
    assert root / "libraries" in synced
    assert target.parent in synced
    assert root / "staging" in synced
