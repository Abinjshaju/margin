"""Integration and unit tests for bulk folder import."""

from __future__ import annotations

import asyncio
import dataclasses
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from margin.errors import StorageFull
from margin.imports.bulk import Rejected, _check_entry, import_folder
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.storage import jobs, libraries
from tests.integration.conftest import make_engine

ROOT = Path(__file__).resolve().parents[2]


def test_cli_help_and_check_entry_offline(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "margin.cli", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "index" in completed.stdout
    assert "import" in completed.stdout

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    folder = tmp_path / "docs"
    folder.mkdir()
    link_out = folder / "escape.txt"
    link_out.symlink_to(outside)
    assert _check_entry(folder.resolve(), link_out, "escape.txt") == Rejected(
        "symlink leads outside folder"
    )

    empty = folder / "empty.txt"
    empty.write_bytes(b"")
    assert _check_entry(folder.resolve(), empty, "empty.txt") == Rejected("empty file")

    sub_dir = folder / "sub"
    sub_dir.mkdir()
    link_dir = folder / "link_sub"
    link_dir.symlink_to(sub_dir)
    assert _check_entry(folder.resolve(), link_dir, "link_sub") == Rejected("symlink to folder")


@pytest.mark.asyncio
async def test_bulk_import_source_id_nfc_unchanged_and_replaced(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_name = f"bulk-{uuid4().hex[:6]}"
        lib_id = await libraries.create(db_pool, lib_name)
        engine = make_engine(db_pool, client, alias_name, tmp_path / "data")

        folder = tmp_path / "folder"
        sub = folder / "cafe\u0301"
        sub.mkdir(parents=True)
        doc_path = sub / "notes.txt"
        doc_path.write_text("first version", encoding="utf-8")

        res1 = await import_folder(engine, lib_name, folder)
        assert (res1.imported, res1.unchanged, res1.failed, res1.skipped) == (1, 0, 0, 0)
        src = await db_pool.fetchval(
            "SELECT source_id FROM documents WHERE library_id = $1", lib_id
        )
        assert src == "caf\u00e9/notes.txt"

        # Second run uploads nothing.
        res2 = await import_folder(engine, lib_name, folder)
        assert (res2.imported, res2.unchanged, res2.failed, res2.skipped) == (0, 1, 0, 0)
        assert (
            await db_pool.fetchval(
                "SELECT count(*) FROM versions v JOIN documents d ON d.id = v.document_id "
                "WHERE d.library_id = $1",
                lib_id,
            )
            == 1
        )

        # Changing the file creates a new version.
        doc_path.write_text("second version", encoding="utf-8")
        res3 = await import_folder(engine, lib_name, folder)
        assert (res3.imported, res3.unchanged, res3.failed, res3.skipped) == (1, 0, 0, 0)
        assert (
            await db_pool.fetchval(
                "SELECT count(*) FROM versions v JOIN documents d ON d.id = v.document_id "
                "WHERE d.library_id = $1",
                lib_id,
            )
            == 2
        )


@pytest.mark.asyncio
async def test_bulk_import_skips_hidden_symlinks_unsupported_and_oversized(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_name = f"skip-{uuid4().hex[:6]}"
        await libraries.create(db_pool, lib_name)
        engine = make_engine(db_pool, client, alias_name, tmp_path / "data")

        outside = tmp_path / "outside.txt"
        outside.write_text("outside", encoding="utf-8")

        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / ".hidden.txt").write_text("hidden", encoding="utf-8")
        (folder / ".hiddendir").mkdir()
        (folder / ".hiddendir" / "inner.txt").write_text("inner", encoding="utf-8")
        (folder / "link_out.txt").symlink_to(outside)
        (folder / "bad.docx").write_bytes(b"PK\x03\x04")
        (folder / "empty.txt").write_bytes(b"")
        (folder / "good.md").write_text("# Valid\n", encoding="utf-8")

        res = await import_folder(engine, lib_name, folder)
        assert res.imported == 1
        assert res.skipped >= 5
        assert res.failed == 0


@pytest.mark.asyncio
async def test_bulk_import_waits_when_queue_is_full_and_stops_on_storage_full(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports import bulk as bulk_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_name = f"waitq-{uuid4().hex[:6]}"
        await libraries.create(db_pool, lib_name)
        engine = make_engine(db_pool, client, alias_name, tmp_path / "data")
        engine = dataclasses.replace(
            engine, settings=dataclasses.replace(engine.settings, max_queued_imports=1)
        )
        monkeypatch.setattr(bulk_mod, "INITIAL_WAIT_SECONDS", 0.05)

        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "a.txt").write_text("file a", encoding="utf-8")
        (folder / "b.txt").write_text("file b", encoding="utf-8")

        async def ok_embed(texts: list[str], _kind: str) -> list[list[float]]:
            return [[1.0] + [0.0] * 767 for _ in texts]

        async def drain_one() -> None:
            for _ in range(40):
                j = await jobs.claim(db_pool, IMPORT_LEASE)
                if j is not None:
                    await run_import(engine, j, embed_fn=ok_embed)
                    return
                await asyncio.sleep(0.02)

        drain_task = asyncio.create_task(drain_one())
        res = await import_folder(engine, lib_name, folder)
        await drain_task
        assert res.imported == 2

        # StorageFull ends the command immediately. The queue has room again.
        await drain_one()
        engine_full = dataclasses.replace(
            engine, settings=dataclasses.replace(engine.settings, max_disk_gb=0)
        )
        (folder / "c.txt").write_text("file c", encoding="utf-8")
        with pytest.raises(StorageFull):
            await import_folder(engine_full, lib_name, folder)


@pytest.mark.asyncio
async def test_bulk_import_file_read_os_error_fails_file_instead_of_waiting(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports import bulk as bulk_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_name = f"ioerr-{uuid4().hex[:6]}"
        await libraries.create(db_pool, lib_name)
        engine = make_engine(db_pool, client, alias_name, tmp_path / "data")

        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "bad.txt").write_text("unreadable later", encoding="utf-8")

        real_check = bulk_mod._check_entry

        def check_then_remove(root: Path, path: Path, rel_posix: str):
            checked = real_check(root, path, rel_posix)
            path.unlink()  # so the real open in the upload fails
            return checked

        monkeypatch.setattr(bulk_mod, "_check_entry", check_then_remove)
        res = await import_folder(engine, lib_name, folder)
        assert res.failed == 1
        assert res.imported == 0


@pytest.mark.asyncio
async def test_bulk_import_wait_and_ctrl_c_resume(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_name = f"ctrlc-{uuid4().hex[:6]}"
        await libraries.create(db_pool, lib_name)
        engine = make_engine(db_pool, client, alias_name, tmp_path / "data")

        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "1.txt").write_text("one", encoding="utf-8")
        (folder / "2.txt").write_text("two", encoding="utf-8")

        stop = asyncio.Event()
        stop.set()
        res1 = await import_folder(engine, lib_name, folder, stop=stop)
        assert res1.imported == 0

        res2 = await import_folder(engine, lib_name, folder)
        assert res2.imported == 2
