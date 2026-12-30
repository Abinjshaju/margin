"""Integration tests for document deletion and concurrent delete-during-import."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID, uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.imports.accept import Upload, accept_upload
from margin.imports.delete import run_delete
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.scope import LibraryScope, SearchScope
from margin.services.search.qdrant_index import IndexWriter, QdrantIndex, point_id
from margin.settings import Settings
from margin.storage import jobs, libraries
from margin.storage.files import FileStore


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


@pytest.mark.asyncio
async def test_delete_during_import_leaves_nothing(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, col_name = qdrant_env
    lib_id = await libraries.create(db_pool, f"del-{uuid4().hex[:6]}")
    scope = LibraryScope(lib_id)
    engine = Engine(
        pool=db_pool,
        files=FileStore(tmp_path),
        settings=Settings.from_env(),
        qdrant=client,
        writer=IndexWriter(client, alias_name),
        alias_name=alias_name,
    )

    accepted = await accept_upload(
        engine, scope, Upload(_chunks(b"delete while importing"), "doc.txt")
    )
    import_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert import_job is not None

    entered_write = asyncio.Event()
    allow_write = asyncio.Event()
    assert engine.writer is not None
    orig_write = engine.writer.write

    async def slow_write(conn, target, texts, vectors, *, positions=None):
        await orig_write(conn, target, texts, vectors, positions=positions)
        entered_write.set()
        await allow_write.wait()

    engine.writer.write = slow_write  # type: ignore[method-assign]

    async def ok_embed(texts: list[str], _kind: str) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]

    async with asyncio.timeout(15):
        import_task = asyncio.create_task(run_import(engine, import_job, embed_fn=ok_embed))
        await entered_write.wait()

        # Points are in Qdrant before deletion.
        pts_before = await client.retrieve(
            collection_name=col_name, ids=[point_id(accepted.version_id, 0)]
        )
        assert len(pts_before) == 1

        # Start deletion as a task; it must wait because import holds FOR SHARE on the document.
        async def _delete_doc() -> UUID:
            await db_pool.execute(
                "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
                accepted.document_id,
            )
            dj_id = uuid4()
            await db_pool.execute(
                "INSERT INTO jobs (id, library_id, kind, document_id, state) "
                "VALUES ($1, $2, 'delete', $3, 'queued')",
                dj_id,
                lib_id,
                accepted.document_id,
            )
            dj = await jobs.claim(db_pool, IMPORT_LEASE)
            assert dj is not None and dj.id == dj_id
            await run_delete(engine, dj)
            return dj_id

        del_task = asyncio.create_task(_delete_doc())
        await asyncio.sleep(0.05)
        assert not del_task.done()

        allow_write.set()
        del_job_id = await del_task
        await import_task

    pts_after = await client.retrieve(
        collection_name=col_name, ids=[point_id(accepted.version_id, 0)]
    )
    assert pts_after == []

    assert (
        await db_pool.fetchval("SELECT 1 FROM documents WHERE id = $1", accepted.document_id)
        is None
    )
    assert (
        await db_pool.fetchval("SELECT 1 FROM versions WHERE id = $1", accepted.version_id) is None
    )
    assert await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", del_job_id) == "ready"
    assert not (tmp_path / "libraries" / str(lib_id) / str(accepted.version_id)).exists()

    q_index = QdrantIndex(db_pool, client, alias_name)
    assert await q_index.has_passages(SearchScope(scope)) is False
    assert await q_index.dense_search(SearchScope(scope), [1.0] + [0.0] * 767, 5) == []


@pytest.mark.asyncio
async def test_delete_retries_on_os_error_and_never_fails(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.integration.conftest import make_engine

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"delerr-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"delete err"), "a.txt")
    )
    del_job_id = uuid4()
    await db_pool.execute(
        "INSERT INTO jobs (id, library_id, kind, document_id, state) "
        "VALUES ($1, $2, 'delete', $3, 'queued')",
        del_job_id,
        lib_id,
        accepted.document_id,
    )
    del_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert del_job is not None and del_job.id == del_job_id

    monkeypatch.setattr(
        engine.files, "delete", lambda *_a: (_ for _ in ()).throw(OSError("disk err"))
    )
    await run_delete(engine, del_job)

    row = await db_pool.fetchrow("SELECT state, outage_waits FROM jobs WHERE id = $1", del_job_id)
    assert row is not None
    assert row["state"] == "queued"
    assert row["outage_waits"] == 1


@pytest.mark.asyncio
async def test_repeated_upload_after_deletion_with_same_key_creates_new_document(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    from tests.integration.conftest import make_engine

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"delkey-{uuid4().hex[:6]}")
    scope = LibraryScope(lib_id)
    engine = make_engine(db_pool, client, alias_name, tmp_path)

    first = await accept_upload(
        engine, scope, Upload(_chunks(b"doc v1"), "a.txt", idempotency_key="same-key")
    )
    del_job_id = uuid4()
    await db_pool.execute(
        "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1", first.document_id
    )
    await db_pool.execute(
        "INSERT INTO jobs (id, library_id, kind, document_id, state) "
        "VALUES ($1, $2, 'delete', $3, 'queued')",
        del_job_id,
        lib_id,
        first.document_id,
    )
    del_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert del_job is not None
    await run_delete(engine, del_job)

    second = await accept_upload(
        engine, scope, Upload(_chunks(b"doc v1"), "a.txt", idempotency_key="same-key")
    )
    assert second.created is True
    assert second.document_id != first.document_id
