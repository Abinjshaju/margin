"""Integration tests for document deletion and concurrent delete-during-import."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.imports.accept import Upload, accept_upload
from margin.imports.delete import run_delete
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.scope import LibraryScope, SearchScope
from margin.services.search.qdrant_index import IndexWriter, QdrantIndex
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
    client, alias_name, _ = qdrant_env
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

    entered_embed = asyncio.Event()
    allow_embed = asyncio.Event()

    async def slow_embed(texts: list[str], kind: str) -> list[list[float]]:
        del kind
        entered_embed.set()
        await allow_embed.wait()
        return [[1.0] + [0.0] * 767 for _ in texts]

    import_task = asyncio.create_task(run_import(engine, import_job, embed_fn=slow_embed))
    await entered_embed.wait()

    # Mark deleted and run delete job while import is in flight.
    await db_pool.execute(
        "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
        accepted.document_id,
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
    await run_delete(engine, del_job)

    allow_embed.set()
    await import_task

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
