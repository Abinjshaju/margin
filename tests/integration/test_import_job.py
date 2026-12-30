"""Integration tests for import execution, leases, outages, versions, and sweep."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

import asyncpg
import httpx
import openai
import pytest
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.imports import lease as lease_mod
from margin.imports.accept import Accepted, Upload, accept_upload
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.imports.importing import publishing as publishing_mod
from margin.imports.importing import run as run_mod
from margin.imports.importing.common import PermanentImportError
from margin.imports.importing.errors import record_db_outage
from margin.imports.sweep import sweep
from margin.scope import LibraryScope, SearchScope
from margin.services import providers
from margin.services.providers import ModelEndpoint, ModelUnavailable
from margin.services.search import collections
from margin.services.search.qdrant_index import QdrantIndex, point_id
from margin.storage import documents, jobs, libraries
from margin.storage.jobs import ClaimedJob
from margin.storage.locks import version_file_lock_key
from margin.worker.loop import run_worker
from tests.integration.conftest import make_engine


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def _ok_embed(texts: list[str], kind: str) -> list[list[float]]:
    del kind
    return [[1.0] + [0.0] * 767 for _ in texts]


def _make_engine(pool: asyncpg.Pool, client: AsyncQdrantClient, alias_name: str, tmp_path: Path):
    return make_engine(pool, client, alias_name, tmp_path)


@pytest.mark.asyncio
async def test_paused_worker_changes_nothing_after_losing_its_lease(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"lease-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"hello world"), "a.txt")
    )

    old_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert old_job is not None

    async def lose_lease_in_embed(texts: list[str], kind: str) -> list[list[float]]:
        await db_pool.execute(
            "UPDATE jobs SET lease_until = clock_timestamp() - interval '5 seconds' WHERE id = $1",
            old_job.id,
        )
        new_job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert new_job is not None and new_job.claim == old_job.claim + 1
        return await _ok_embed(texts, kind)

    await run_import(engine, old_job, embed_fn=lose_lease_in_embed)
    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id)
        == "processing"
    )
    assert (
        await db_pool.fetchval(
            "SELECT count(*) FROM passage_vectors WHERE version_id = $1", accepted.version_id
        )
        == 0
    )
    assert (
        await db_pool.fetchval(
            "SELECT published_version_id FROM documents WHERE id = $1", accepted.document_id
        )
        is None
    )


@pytest.mark.asyncio
async def test_a_model_with_another_vector_size_fails_and_says_so(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"size-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"some text"), "a.txt")
    )

    async def large_vectors(texts: list[str], _kind: str) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]

    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=large_vectors)
    row = await db_pool.fetchrow("SELECT state, reason FROM jobs WHERE id = $1", accepted.job_id)
    assert row is not None and row["state"] == "failed"
    assert "returns 1536 numbers per text; Margin needs a model with 768" in row["reason"]


@pytest.mark.asyncio
async def test_model_outage_waits_and_then_finishes(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"outage-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"outage recovery"), "a.txt")
    )

    async def failing_embed(_texts: list[str], _kind: str) -> list[list[float]]:
        raise ModelUnavailable("embedding server down")

    for expected_waits in range(1, 7):
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None
        await run_import(engine, job, embed_fn=failing_embed)
        row = await db_pool.fetchrow(
            "SELECT state, outage_waits FROM jobs WHERE id = $1", accepted.job_id
        )
        assert row is not None and row["state"] == "queued"
        assert row["outage_waits"] == expected_waits
        await db_pool.execute(
            "UPDATE jobs SET run_after = clock_timestamp() - interval '1 second' WHERE id = $1",
            accepted.job_id,
        )

    final_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert final_job is not None
    await run_import(engine, final_job, embed_fn=_ok_embed)
    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id) == "ready"
    )


@pytest.mark.asyncio
async def test_bad_file_and_failed_new_version_keep_old_one(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"ver-{uuid4().hex[:6]}")
    scope = LibraryScope(lib_id)
    engine = _make_engine(db_pool, client, alias_name, tmp_path)

    v1 = await accept_upload(engine, scope, Upload(_chunks(b"good v1"), "doc.txt", source_id="s1"))
    j1 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j1 is not None
    await run_import(engine, j1, embed_fn=_ok_embed)
    q_index = QdrantIndex(db_pool, client, alias_name)
    assert [
        h["version_id"] for h in await q_index.dense_search(SearchScope(scope), [0.1] * 768, 5)
    ] == [str(v1.version_id)]

    v2 = await accept_upload(
        engine, scope, Upload(_chunks(b"%PDF-1.4 broken"), "doc.pdf", source_id="s1")
    )
    j2 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j2 is not None
    await run_import(engine, j2, embed_fn=_ok_embed)

    assert await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", v2.job_id) == "failed"
    assert (
        await db_pool.fetchval("SELECT state FROM versions WHERE id = $1", v2.version_id)
        == "failed"
    )
    assert (
        await db_pool.fetchval(
            "SELECT published_version_id FROM documents WHERE id = $1", v1.document_id
        )
        == v1.version_id
    )
    assert [
        h["version_id"] for h in await q_index.dense_search(SearchScope(scope), [0.1] * 768, 5)
    ] == [str(v1.version_id)]


@pytest.mark.asyncio
async def test_newer_version_wins_in_either_finishing_order(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"order-{uuid4().hex[:6]}")
    scope = LibraryScope(lib_id)
    engine = _make_engine(db_pool, client, alias_name, tmp_path)

    v1 = await accept_upload(engine, scope, Upload(_chunks(b"v1 text"), "doc.txt", source_id="s1"))
    v2 = await accept_upload(engine, scope, Upload(_chunks(b"v2 text"), "doc.txt", source_id="s1"))

    j1 = await jobs.claim(db_pool, IMPORT_LEASE)
    j2 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j1 is not None and j2 is not None

    # Finish v2 first, then v1.
    await run_import(engine, j2, embed_fn=_ok_embed)
    await run_import(engine, j1, embed_fn=_ok_embed)

    assert (
        await db_pool.fetchval(
            "SELECT published_version_id FROM documents WHERE id = $1", v1.document_id
        )
        == v2.version_id
    )
    assert (
        await db_pool.fetchval("SELECT state FROM versions WHERE id = $1", v1.version_id)
        == "superseded"
    )
    assert await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", v1.job_id) == "ready"


@pytest.mark.asyncio
async def test_replaced_file_opens_for_24_hours_then_goes_and_unclaimed_files_sweep(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"sweep-{uuid4().hex[:6]}")
    scope = LibraryScope(lib_id)
    engine = _make_engine(db_pool, client, alias_name, tmp_path)

    v1 = await accept_upload(engine, scope, Upload(_chunks(b"old text"), "doc.txt", source_id="s1"))
    j1 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j1 is not None
    await run_import(engine, j1, embed_fn=_ok_embed)

    v2 = await accept_upload(engine, scope, Upload(_chunks(b"new text"), "doc.txt", source_id="s1"))
    j2 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j2 is not None
    await run_import(engine, j2, embed_fn=_ok_embed)

    # Immediately after replacement: sweep purges index/passages/vectors, keeps file for 24h.
    await sweep(engine)
    assert engine.files.open(lib_id, v1.version_id).is_file()
    assert (
        await db_pool.fetchval("SELECT count(*) FROM passages WHERE version_id = $1", v1.version_id)
        == 0
    )

    # After 24h: sweep removes file and row of v1.
    await db_pool.execute(
        "UPDATE versions SET superseded_at = clock_timestamp() - interval '25 hours' WHERE id = $1",
        v1.version_id,
    )
    orphan_file = tmp_path / "libraries" / str(lib_id) / str(uuid4())
    orphan_file.write_bytes(b"orphan")

    old_time = os.path.getmtime(orphan_file) - 7200
    os.utime(orphan_file, (old_time, old_time))

    await sweep(engine)
    assert not orphan_file.exists()
    assert await db_pool.fetchval("SELECT 1 FROM versions WHERE id = $1", v1.version_id) is None
    assert engine.files.open(lib_id, v2.version_id).is_file()


@pytest.mark.asyncio
async def test_worker_stops_cleanly_on_stop_event(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"stop-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"stop cleanly"), "a.txt")
    )

    stop = asyncio.Event()

    async def stop_after_embed(texts: list[str], kind: str) -> list[list[float]]:
        stop.set()
        return await _ok_embed(texts, kind)

    async with asyncio.timeout(10):
        await run_worker(engine, stop, embed_fn=stop_after_embed)
    row = await db_pool.fetchrow("SELECT state, attempts FROM jobs WHERE id = $1", accepted.job_id)
    assert row is not None
    assert row["state"] == "queued"
    assert row["attempts"] == 0
    assert await documents.get(db_pool, LibraryScope(lib_id), accepted.document_id) is not None
    q_index = QdrantIndex(db_pool, client, alias_name)
    assert await q_index.has_passages(SearchScope(LibraryScope(lib_id))) is False


@pytest.mark.asyncio
async def test_repeatedly_crashing_job_fails_after_five_expired_leases(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"toomany-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"oom doc"), "oom.txt")
    )

    await db_pool.execute("UPDATE jobs SET attempts = 5 WHERE id = $1", accepted.job_id)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None and job.attempts == 6

    await run_import(engine, job, embed_fn=_ok_embed)
    row = await db_pool.fetchrow("SELECT state, reason FROM jobs WHERE id = $1", accepted.job_id)
    assert row is not None and row["state"] == "failed"
    assert row["reason"] == "The import stopped unexpectedly too many times."


@pytest.mark.asyncio
async def test_renewal_survives_short_db_error(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports import lease as lease_mod

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"renew-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"renew doc"), "a.txt")
    )
    job = await jobs.claim(db_pool, timedelta(seconds=2))
    assert job is not None

    monkeypatch.setattr(lease_mod, "LEASE_RENEW_INTERVAL", 0.05)
    real_renew = jobs.renew
    calls = 0

    async def flaky_renew(pool, claimed, lease):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncpg.PostgresConnectionError("brief blip")
        return await real_renew(pool, claimed, lease)

    monkeypatch.setattr(jobs, "renew", flaky_renew)

    async def slow_embed(texts: list[str], kind: str) -> list[list[float]]:
        await asyncio.sleep(0.15)
        return await _ok_embed(texts, kind)

    await run_import(engine, job, embed_fn=slow_embed, lease=timedelta(seconds=2))
    assert calls >= 2
    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id) == "ready"
    )


@pytest.mark.asyncio
async def test_worker_survives_claim_db_outage(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.worker import loop as loop_mod

    client, alias_name, _ = qdrant_env
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    stop = asyncio.Event()
    calls = 0
    real_claim = jobs.claim

    async def flaky_claim(pool, lease):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncpg.PostgresConnectionError("db down")
        stop.set()
        return await real_claim(pool, lease)

    monkeypatch.setattr(jobs, "claim", flaky_claim)
    monkeypatch.setattr(loop_mod, "MAX_ERROR_BACKOFF_SECONDS", 0.05)

    async def fast_wait(ev, _sec):
        await asyncio.sleep(0.01)

    monkeypatch.setattr(loop_mod, "_wait_for_stop", fast_wait)
    async with asyncio.timeout(10):
        await run_worker(engine, stop)
    assert calls == 2


@pytest.mark.asyncio
async def test_embedding_404_is_retried_as_model_unavailable(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"e404-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"embed 404"), "a.txt")
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    endpoint = ModelEndpoint("http://localhost/v1", "ollama", "missing-model")
    monkeypatch.setattr(providers, "resolve_endpoint", lambda _job: endpoint)

    async with openai.AsyncOpenAI(
        api_key="ollama",
        base_url=endpoint.base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as oai_client:
        monkeypatch.setattr(providers, "get_client", lambda _ep: oai_client)
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None
        await run_import(engine, job)

    row = await db_pool.fetchrow(
        "SELECT state, reason, outage_waits FROM jobs WHERE id = $1", accepted.job_id
    )
    assert row is not None
    assert row["state"] == "queued"
    assert "404" in row["reason"]
    assert row["outage_waits"] == 1


@pytest.mark.asyncio
async def test_sweep_purges_failed_version_passages_and_vectors(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"failpurge-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"will fail"), "a.txt")
    )
    await db_pool.execute(
        "INSERT INTO passages (version_id, position, page, text) VALUES ($1, 0, 1, 'x')",
        accepted.version_id,
    )
    await db_pool.execute("UPDATE versions SET state = 'failed' WHERE id = $1", accepted.version_id)

    await sweep(engine)
    assert (
        await db_pool.fetchval(
            "SELECT count(*) FROM passages WHERE version_id = $1", accepted.version_id
        )
        == 0
    )
    assert (
        await db_pool.fetchval(
            "SELECT index_purged FROM versions WHERE id = $1", accepted.version_id
        )
        is True
    )


@pytest.mark.asyncio
async def test_worker_survives_db_outage_inside_handler(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.worker import loop as loop_mod

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"outage-h-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(b"outage body 1"), "a.txt"))
    second = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"outage body 2"), "b.txt")
    )

    stop = asyncio.Event()
    calls = 0

    async def flaky_import(
        _engine,
        job,
        *,
        embed_fn=None,
        stop=None,
        crash_hook=None,
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncpg.PostgresConnectionError("lost db inside handler")
        await run_import(_engine, job, embed_fn=embed_fn, stop=stop, crash_hook=crash_hook)
        if stop is not None:
            stop.set()

    async def ok_embed(texts: list[str], _kind: str) -> list[list[float]]:
        return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(loop_mod, "run_import", flaky_import)
    monkeypatch.setattr(loop_mod, "MAX_ERROR_BACKOFF_SECONDS", 0.05)

    async def fast_wait(_ev, _sec) -> None:
        await asyncio.sleep(0.01)

    monkeypatch.setattr(loop_mod, "_wait_for_stop", fast_wait)
    async with asyncio.timeout(10):
        await run_worker(engine, stop, embed_fn=ok_embed)
    assert calls == 2
    pub = await db_pool.fetchval(
        "SELECT published_version_id FROM documents WHERE id = $1", second.document_id
    )
    assert pub == second.version_id


@pytest.mark.asyncio
async def test_missing_vector_fails_instead_of_publishing_with_gaps(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports.importing import run as run_mod

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"gap-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    text = ("Paragraph one. " * 200) + "\n\n" + ("Paragraph two. " * 200)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(text.encode("utf-8")), "gap.txt")
    )

    async def ok_embed(texts: list[str], _kind: str) -> list[list[float]]:
        return [[0.1] * 768 for _ in texts]

    orig_ensure_vectors = run_mod.ensure_vectors

    async def drop_one_vector(eng, j, info, total, **kwargs):
        ok = await orig_ensure_vectors(eng, j, info, total, **kwargs)
        await db_pool.execute(
            "DELETE FROM passage_vectors WHERE version_id = $1 AND position = 0",
            accepted.version_id,
        )
        return ok

    monkeypatch.setattr(run_mod, "ensure_vectors", drop_one_vector)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=ok_embed)

    job_row = await db_pool.fetchrow(
        "SELECT state, reason_code FROM jobs WHERE id = $1", accepted.job_id
    )
    assert job_row is not None
    assert job_row["state"] in {"queued", "failed"}
    assert job_row["reason_code"] == "unexpected_error"
    pub = await db_pool.fetchval(
        "SELECT published_version_id FROM documents WHERE id = $1", accepted.document_id
    )
    assert pub is None
    q_index = QdrantIndex(db_pool, client, alias_name)
    assert await q_index.dense_search(SearchScope(LibraryScope(lib_id)), [0.1] * 768, 5) == []


@pytest.mark.asyncio
async def test_db_outage_after_four_unexpected_attempts_still_finishes(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports.importing import run as run_mod

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"out4-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"survive restart"), "ok.txt")
    )
    await db_pool.execute(
        "UPDATE jobs SET attempts = 4, outage_waits = 0 WHERE id = $1", accepted.job_id
    )

    orig_exec = run_mod._execute_import

    async def admin_shutdown_once(*args, **kwargs):
        raise asyncpg.AdminShutdownError("terminating connection due to administrator command")

    monkeypatch.setattr(run_mod, "_execute_import", admin_shutdown_once)
    j1 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j1 is not None
    await run_import(engine, j1, embed_fn=_ok_embed)

    row = await db_pool.fetchrow(
        "SELECT state, attempts, outage_waits FROM jobs WHERE id = $1", accepted.job_id
    )
    assert row is not None
    assert row["state"] == "queued"
    assert row["outage_waits"] == 1
    assert row["attempts"] - row["outage_waits"] == 4

    monkeypatch.setattr(run_mod, "_execute_import", orig_exec)
    await db_pool.execute(
        "UPDATE jobs SET run_after = clock_timestamp() - interval '1 second' WHERE id = $1",
        accepted.job_id,
    )
    j2 = await jobs.claim(db_pool, IMPORT_LEASE)
    assert j2 is not None
    await run_import(engine, j2, embed_fn=_ok_embed)
    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id) == "ready"
    )
    q_index = QdrantIndex(db_pool, client, alias_name)
    assert len(await q_index.dense_search(SearchScope(LibraryScope(lib_id)), [0.1] * 768, 5)) == 1


@pytest.mark.asyncio
async def test_file_os_error_counts_as_unexpected_attempt_not_db_outage(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports.importing import reading as reading_mod

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"ioerr-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"disk error"), "io.txt")
    )
    await db_pool.execute(
        "UPDATE jobs SET attempts = 4, outage_waits = 0 WHERE id = $1", accepted.job_id
    )

    async def disk_fail(*_args, **_kwargs):
        raise OSError("disk read failed")

    monkeypatch.setattr(reading_mod, "read_document", disk_fail)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=_ok_embed)

    row = await db_pool.fetchrow(
        "SELECT state, reason_code FROM jobs WHERE id = $1", accepted.job_id
    )
    assert row is not None
    assert row["state"] == "failed"
    assert row["reason_code"] == "unexpected_error"


@pytest.mark.asyncio
async def test_qdrant_outage_during_import_and_delete_retries(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.errors import ServiceUnavailable
    from margin.imports.delete import run_delete

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"qout-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"qdrant outage"), "q.txt")
    )

    assert engine.writer is not None

    async def qdrant_down(*_args, **_kwargs):
        raise ServiceUnavailable("qdrant down")

    monkeypatch.setattr(engine.writer, "missing", qdrant_down)
    imp_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert imp_job is not None
    await run_import(engine, imp_job, embed_fn=_ok_embed)
    imp_row = await db_pool.fetchrow(
        "SELECT state, reason_code, outage_waits FROM jobs WHERE id = $1", accepted.job_id
    )
    assert imp_row is not None
    assert imp_row["state"] == "queued"
    assert imp_row["reason_code"] == "service_unavailable"
    assert imp_row["outage_waits"] == 1

    del_job_id = uuid4()
    await db_pool.execute(
        "INSERT INTO jobs (id, library_id, kind, document_id, state) "
        "VALUES ($1, $2, 'delete', $3, 'queued')",
        del_job_id,
        lib_id,
        accepted.document_id,
    )
    monkeypatch.setattr(engine.writer, "remove", qdrant_down)
    del_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert del_job is not None and del_job.id == del_job_id
    await run_delete(engine, del_job)
    del_row = await db_pool.fetchrow(
        "SELECT state, reason_code, outage_waits FROM jobs WHERE id = $1", del_job_id
    )
    assert del_row is not None
    assert del_row["state"] == "queued"
    assert del_row["reason_code"] == "service_unavailable"
    assert del_row["outage_waits"] == 1


@pytest.mark.asyncio
async def test_sweep_removes_old_staged_files_and_expired_idempotency_keys(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    import tempfile

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"swp-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)

    await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"idem"), "a.txt", idempotency_key="exp-key")
    )
    await db_pool.execute(
        "UPDATE idempotency_keys SET created_at = clock_timestamp() - interval '25 hours' "
        "WHERE library_id = $1 AND key = 'exp-key'",
        lib_id,
    )

    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    old_staged = staging_dir / f"{uuid4()}.part"
    old_staged.write_bytes(b"stale")
    old_ts = os.path.getmtime(old_staged) - 7200
    os.utime(old_staged, (old_ts, old_ts))

    old_tmp = Path(tempfile.gettempdir()) / f"margin-read-{uuid4().hex}.jsonl"
    old_tmp.write_text("{}\n", encoding="utf-8")
    os.utime(old_tmp, (old_ts, old_ts))

    try:
        await sweep(engine, include_files=True)
        assert not old_staged.exists()
        assert not old_tmp.exists()
        assert (
            await db_pool.fetchval(
                "SELECT 1 FROM idempotency_keys WHERE library_id = $1 AND key = 'exp-key'",
                lib_id,
            )
            is None
        )
    finally:
        old_tmp.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_sweep_isolates_failing_row_and_respects_version_file_lock(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.imports import sweep as sweep_mod
    from margin.storage.locks import version_file_lock_key

    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"iso-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)

    v1 = await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(b"bad"), "v1.txt"))
    v2 = await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(b"good"), "v2.txt"))
    await db_pool.execute(
        "UPDATE versions SET state = 'failed', "
        "superseded_at = clock_timestamp() - interval '1 hour' "
        "WHERE id = ANY($1::uuid[])",
        [v1.version_id, v2.version_id],
    )

    assert engine.writer is not None
    orig_remove = engine.writer.remove

    async def fail_first(conn, version_ids):
        if v1.version_id in version_ids:
            raise RuntimeError("boom on v1")
        await orig_remove(conn, version_ids)

    sweep_mod._failed_versions_until.clear()
    monkeypatch.setattr(engine.writer, "remove", fail_first)
    await sweep(engine, include_files=False)

    assert (
        await db_pool.fetchval("SELECT index_purged FROM versions WHERE id = $1", v1.version_id)
        is False
    )
    assert (
        await db_pool.fetchval("SELECT index_purged FROM versions WHERE id = $1", v2.version_id)
        is True
    )

    # Version-file advisory lock prevents sweeping an in-flight upload file.
    orphan_ver = uuid4()
    orphan_path = tmp_path / "libraries" / str(lib_id) / str(orphan_ver)
    orphan_path.parent.mkdir(parents=True, exist_ok=True)
    orphan_path.write_bytes(b"in-flight")
    old_ts = os.path.getmtime(orphan_path) - 7200
    os.utime(orphan_path, (old_ts, old_ts))

    async with db_pool.acquire() as lock_conn, lock_conn.transaction():
        await lock_conn.execute(
            "SELECT pg_advisory_xact_lock($1)", version_file_lock_key(lib_id, orphan_ver)
        )
        await sweep(engine, include_files=True)
        assert orphan_path.exists()

    await sweep(engine, include_files=True)
    assert not orphan_path.exists()


@pytest.mark.asyncio
async def test_qdrant_down_five_times_during_deleted_import_cleanup_then_finishes(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.errors import ServiceUnavailable
    from margin.services.search.qdrant_index import point_id

    client, alias_name, col_name = qdrant_env
    lib_id = await libraries.create(db_pool, f"delclean-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"deleted cleanup"), "del.txt")
    )

    assert engine.writer is not None
    orig_remove = engine.writer.remove
    remove_calls = 0

    async def flaky_remove(conn, version_ids):
        nonlocal remove_calls
        remove_calls += 1
        if remove_calls <= 5:
            raise ServiceUnavailable("qdrant down during deleted-import cleanup")
        await orig_remove(conn, version_ids)

    monkeypatch.setattr(engine.writer, "remove", flaky_remove)

    async def delete_on_embed(texts: list[str], kind: str) -> list[list[float]]:
        await db_pool.execute(
            "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
            accepted.document_id,
        )
        return await _ok_embed(texts, kind)

    # First 5 attempts hit Qdrant outage during deleted-import cleanup -> queued with outage_waits.
    for attempt in range(1, 6):
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None
        await run_import(engine, job, embed_fn=delete_on_embed)
        row = await db_pool.fetchrow(
            "SELECT state, reason_code, outage_waits FROM jobs WHERE id = $1", accepted.job_id
        )
        assert row is not None
        assert row["state"] == "queued"
        assert row["reason_code"] == "service_unavailable"
        assert row["outage_waits"] == attempt
        await db_pool.execute(
            "UPDATE jobs SET run_after = clock_timestamp() - interval '1 second' WHERE id = $1",
            accepted.job_id,
        )

    # Sixth attempt: Qdrant is back -> cleanup finishes as ready, with no points and no file left.
    final_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert final_job is not None
    await run_import(engine, final_job, embed_fn=delete_on_embed)

    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id) == "ready"
    )
    assert not (tmp_path / "libraries" / str(lib_id) / str(accepted.version_id)).exists()
    pts = await client.retrieve(collection_name=col_name, ids=[point_id(accepted.version_id, 0)])
    assert pts == []


@pytest.mark.asyncio
async def test_one_passage_finished_import_reports_indexing_total_and_done_equal(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"onep-{uuid4().hex[:6]}")
    engine = _make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine, LibraryScope(lib_id), Upload(_chunks(b"single passage"), "one.txt")
    )
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=_ok_embed)

    row = await db_pool.fetchrow(
        "SELECT state, phase, done, total FROM jobs WHERE id = $1", accepted.job_id
    )
    assert row is not None
    assert row["state"] == "ready"
    assert row["phase"] == "indexing"
    assert row["total"] == 1
    assert row["done"] == 1


async def _claimed_after_four_unexpected_attempts(pool: asyncpg.Pool, job_id: UUID) -> ClaimedJob:
    await pool.execute("UPDATE jobs SET attempts = 4 WHERE id = $1", job_id)
    job = await jobs.claim(pool, IMPORT_LEASE)
    assert job is not None and job.attempts == 5
    return job


async def _expire_lease(pool: asyncpg.Pool, job_id: UUID) -> None:
    await pool.execute(
        "UPDATE jobs SET lease_until = clock_timestamp() - interval '1 second' WHERE id = $1",
        job_id,
    )


async def _soft_delete(pool: asyncpg.Pool, document_id: UUID) -> None:
    await pool.execute(
        "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1", document_id
    )


async def _job_row(pool: asyncpg.Pool, job_id: UUID) -> asyncpg.Record:
    row = await pool.fetchrow(
        "SELECT state, claim, attempts, outage_waits, reason_code, lease_until "
        "FROM jobs WHERE id = $1",
        job_id,
    )
    assert row is not None
    return row


async def _accepted_import(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    text: bytes,
) -> tuple[Engine, Accepted, UUID]:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"fix4-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(text), "f.txt"))
    return engine, accepted, lib_id


async def _finish_queued_import(engine: Engine, job_id: UUID) -> None:
    await engine.pool.execute(
        "UPDATE jobs SET run_after = clock_timestamp() - interval '1 second' WHERE id = $1",
        job_id,
    )
    job = await jobs.claim(engine.pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=_ok_embed)
    assert (await _job_row(engine.pool, job_id))["state"] == "ready"


@pytest.mark.asyncio
async def test_outage_longer_than_the_lease_costs_no_attempt(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"long outage")
    job = await _claimed_after_four_unexpected_attempts(db_pool, accepted.job_id)

    async def shut_down_after_the_lease(*_args, **_kwargs):
        await _expire_lease(db_pool, accepted.job_id)
        raise asyncpg.AdminShutdownError("restart")

    with monkeypatch.context() as patch:
        patch.setattr(run_mod, "_execute_import", shut_down_after_the_lease)
        await run_import(engine, job, embed_fn=_ok_embed)

    row = await _job_row(db_pool, accepted.job_id)
    assert (row["state"], row["outage_waits"]) == ("queued", 1)
    await _finish_queued_import(engine, accepted.job_id)


@pytest.mark.asyncio
async def test_claim_lost_after_failed_renewals_is_recorded_as_an_outage(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"renewals")
    job = await _claimed_after_four_unexpected_attempts(db_pool, accepted.job_id)
    renewal_failed = asyncio.Event()

    async def failing_renew(*_args, **_kwargs):
        renewal_failed.set()
        raise asyncpg.PostgresConnectionError("db down")

    async def lose_claim(*_args, **_kwargs):
        await renewal_failed.wait()
        await _expire_lease(db_pool, accepted.job_id)
        raise jobs.LostClaim("lease ran out")

    with monkeypatch.context() as patch:
        patch.setattr(lease_mod, "LEASE_RENEW_INTERVAL", 0.01)
        patch.setattr(jobs, "renew", failing_renew)
        patch.setattr(run_mod, "_execute_import", lose_claim)
        async with asyncio.timeout(10):
            await run_import(engine, job, embed_fn=_ok_embed)

    row = await _job_row(db_pool, accepted.job_id)
    assert (row["state"], row["outage_waits"]) == ("queued", 1)
    await _finish_queued_import(engine, accepted.job_id)


@pytest.mark.asyncio
async def test_outage_of_a_job_claimed_by_someone_else_changes_nothing(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"taken over")
    old_job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert old_job is not None
    await _expire_lease(db_pool, accepted.job_id)
    assert await jobs.claim(db_pool, IMPORT_LEASE) is not None
    before = dict(await _job_row(db_pool, accepted.job_id))

    with caplog.at_level(logging.INFO, logger="margin.imports.importing.errors"):
        await record_db_outage(engine, old_job, None)

    assert dict(await _job_row(db_pool, accepted.job_id)) == before
    assert "Did not record DB outage" in caplog.text


@pytest.mark.asyncio
async def test_outage_is_recorded_while_the_worker_is_stopping(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"stopping")
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    stop = asyncio.Event()
    stop.set()

    await record_db_outage(engine, job, stop)

    row = await _job_row(db_pool, accepted.job_id)
    assert (row["state"], row["outage_waits"]) == ("queued", 1)


@pytest.mark.asyncio
async def test_deleted_document_out_of_attempts_ends_as_deleted(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    engine, accepted, lib_id = await _accepted_import(db_pool, qdrant_env, tmp_path, b"gone")
    await _soft_delete(db_pool, accepted.document_id)
    await db_pool.execute("UPDATE jobs SET attempts = 5 WHERE id = $1", accepted.job_id)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None

    await run_import(engine, job, embed_fn=_ok_embed)

    assert (await _job_row(db_pool, accepted.job_id))["state"] == "ready"
    assert not (tmp_path / "libraries" / str(lib_id) / str(accepted.version_id)).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("boom"), PermanentImportError("missing_file", "The file is gone.")]
)
async def test_error_on_the_last_attempt_of_a_deleted_document_ends_as_deleted(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"deleted late")
    job = await _claimed_after_four_unexpected_attempts(db_pool, accepted.job_id)

    async def delete_then_fail(*_args, **_kwargs):
        await _soft_delete(db_pool, accepted.document_id)
        raise error

    monkeypatch.setattr(run_mod, "_execute_import", delete_then_fail)
    await run_import(engine, job, embed_fn=_ok_embed)

    assert (await _job_row(db_pool, accepted.job_id))["state"] == "ready"


@pytest.mark.asyncio
async def test_failing_cleanup_of_a_deleted_document_is_retried_not_failed(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"cleanup")
    await _soft_delete(db_pool, accepted.document_id)
    await db_pool.execute("UPDATE jobs SET attempts = 5 WHERE id = $1", accepted.job_id)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None

    async def broken_remove(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine.writer, "remove", broken_remove)
    await run_import(engine, job, embed_fn=_ok_embed)

    assert (await _job_row(db_pool, accepted.job_id))["state"] == "queued"


@pytest.mark.asyncio
async def test_collection_that_appears_before_publishing_gets_every_point_live(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, alias_name, _ = qdrant_env
    engine, accepted, _ = await _accepted_import(db_pool, qdrant_env, tmp_path, b"late building")
    building = f"{alias_name}_77"
    real_ensure = publishing_mod.ensure_indexed

    async def register_building_afterwards(*args, **kwargs):
        done = await real_ensure(*args, **kwargs)
        await collections.create_qdrant_collection(client, building)
        await db_pool.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            building,
            json.dumps(collections.expected_profile("nomic-embed-text:latest")),
        )
        return done

    monkeypatch.setattr(publishing_mod, "ensure_indexed", register_building_afterwards)
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=_ok_embed)

    points = await client.retrieve(collection_name=building, ids=[point_id(accepted.version_id, 0)])
    assert [point.payload["live"] for point in points] == [True]


@pytest.mark.asyncio
async def test_upload_holds_the_version_file_lock_while_it_keeps_the_file(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, alias_name, _ = qdrant_env
    lib_id = await libraries.create(db_pool, f"lock-{uuid4().hex[:6]}")
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    real_keep = engine.files.keep
    obtained: list[bool] = []

    async def keep_and_probe(staged, library_id, version_id):
        async with db_pool.acquire() as conn, conn.transaction():
            obtained.append(
                await conn.fetchval(
                    "SELECT pg_try_advisory_xact_lock($1)",
                    version_file_lock_key(library_id, version_id),
                )
            )
        return await real_keep(staged, library_id, version_id)

    monkeypatch.setattr(engine.files, "keep", keep_and_probe)
    await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(b"locked"), "l.txt"))

    assert obtained == [False]
