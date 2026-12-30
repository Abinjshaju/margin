"""Integration tests for zero-downtime index rebuild and index consistency check."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from margin.imports.accept import Upload, accept_upload
from margin.imports.delete import run_delete
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.reporting import noop_report
from margin.scope import LibraryScope, SearchScope
from margin.services import providers
from margin.services.search import collections
from margin.services.search.index_check import check_index
from margin.services.search.qdrant_index import QdrantIndex, point_id
from margin.services.search.rebuild import rebuild_index
from margin.storage import jobs, libraries
from tests.integration.conftest import make_engine

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _embedding_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARGIN_EMBEDDING_MODEL", "nomic-embed-text:latest")


def test_nomic_embed_text_alias_normalization_in_profile() -> None:
    assert collections.expected_profile("nomic-embed-text") == collections.expected_profile(
        "nomic-embed-text:latest"
    )


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def _ok_embed(texts: list[str], _kind: str) -> list[list[float]]:
    return [[1.0] + [0.0] * 767 for _ in texts]


async def _seed_published(
    db_pool: asyncpg.Pool,
    client: AsyncQdrantClient,
    alias_name: str,
    tmp_path: Path,
    lib_id,
    text: str,
    *,
    source_id: str | None = None,
):
    engine = make_engine(db_pool, client, alias_name, tmp_path)
    accepted = await accept_upload(
        engine,
        LibraryScope(lib_id),
        Upload(_chunks(text.encode("utf-8")), "doc.txt", source_id=source_id),
    )
    job = await jobs.claim(db_pool, IMPORT_LEASE)
    assert job is not None
    await run_import(engine, job, embed_fn=_ok_embed)
    return accepted


@pytest.mark.asyncio
async def test_searches_work_throughout_a_rebuild(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-live-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        stable = await _seed_published(
            db_pool, client, alias_name, tmp_path, lib_id, "stable anchor evidence", source_id="s1"
        )
        to_delete = await _seed_published(
            db_pool, client, alias_name, tmp_path, lib_id, "ephemeral text", source_id="s2"
        )

        index = QdrantIndex(db_pool, client, alias_name)
        scope = SearchScope(LibraryScope(lib_id))
        stop_search = asyncio.Event()
        search_counts: list[int] = []

        async def search_loop() -> None:
            while not stop_search.is_set():
                hits = await index.dense_search(scope, [1.0] + [0.0] * 767, 10)
                doc_ids = {h["document_id"] for h in hits}
                assert str(stable.document_id) in doc_ids
                search_counts.append(len(hits))
                await asyncio.sleep(0.01)

        search_task = asyncio.create_task(search_loop())
        try:
            # Concurrently add, replace, and delete while rebuilding.
            await _seed_published(
                db_pool,
                client,
                alias_name,
                tmp_path,
                lib_id,
                "added during rebuild",
                source_id="s3",
            )
            await _seed_published(
                db_pool,
                client,
                alias_name,
                tmp_path,
                lib_id,
                "stable anchor replacement",
                source_id="s1",
            )
            await db_pool.execute(
                "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
                to_delete.document_id,
            )
            dj_id = uuid4()
            await db_pool.execute(
                "INSERT INTO jobs (id, library_id, kind, document_id, state) "
                "VALUES ($1, $2, 'delete', $3, 'queued')",
                dj_id,
                lib_id,
                to_delete.document_id,
            )
            dj = await jobs.claim(db_pool, IMPORT_LEASE)
            assert dj is not None
            await run_delete(engine, dj)

            result = await rebuild_index(engine)
            assert result.collection != ""
        finally:
            stop_search.set()
            await search_task

        assert len(search_counts) >= 1
        final_hits = await index.dense_search(scope, [1.0] + [0.0] * 767, 10)
        final_ids = {h["document_id"] for h in final_hits}
        assert str(stable.document_id) in final_ids
        assert str(to_delete.document_id) not in final_ids


@pytest.mark.asyncio
async def test_rebuild_never_calls_the_embedding_model(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-noemb-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(
            db_pool, client, alias_name, tmp_path, lib_id, "stored vector evidence"
        )

        async def forbid_embed(*_args, **_kwargs):
            raise AssertionError("embed_texts must never be called during rebuild")

        monkeypatch.setattr(providers, "embed_texts", forbid_embed)
        result = await rebuild_index(engine)
        assert result.versions >= 1

        index = QdrantIndex(db_pool, client, alias_name)
        hits = await index.dense_search(SearchScope(LibraryScope(lib_id)), [1.0] + [0.0] * 767, 5)
        assert [h["document_id"] for h in hits] == [str(doc.document_id)]


@pytest.mark.asyncio
async def test_deleted_document_is_not_resurrected(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-del-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "delete me")

        await db_pool.execute(
            "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1", doc.document_id
        )
        res = await rebuild_index(engine)
        pts = await client.retrieve(
            collection_name=res.collection, ids=[point_id(doc.version_id, 0)]
        )
        assert pts == []


@pytest.mark.asyncio
async def test_import_started_before_the_rebuild_is_complete_in_the_new_index(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-imp-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        accepted = await accept_upload(
            engine, LibraryScope(lib_id), Upload(_chunks(b"concurrent import"), "c.txt")
        )
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None

        entered = asyncio.Event()
        allow = asyncio.Event()

        async def paused_embed(texts: list[str], kind: str) -> list[list[float]]:
            entered.set()
            await allow.wait()
            return await _ok_embed(texts, kind)

        imp_task = asyncio.create_task(run_import(engine, job, embed_fn=paused_embed))
        await entered.wait()

        reb_task = asyncio.create_task(rebuild_index(engine))
        await asyncio.sleep(0.05)
        allow.set()
        await imp_task
        res = await reb_task

        pts = await client.retrieve(
            collection_name=res.collection, ids=[point_id(accepted.version_id, 0)]
        )
        assert len(pts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("crash_at", ["before_alias_switch", "after_alias_switch"])
async def test_interrupted_rebuild_can_be_run_again(
    db_pool: asyncpg.Pool,
    test_database_url: str,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    crash_at: str,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        qdrant_url = os.environ["MARGIN_TEST_QDRANT_URL"]
        lib_id = await libraries.create(db_pool, f"reb-crash-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "crash safe")

        child_code = (
            "import asyncio, os\n"
            "from pathlib import Path\n"
            "from qdrant_client import AsyncQdrantClient\n"
            "from margin.engine import Engine\n"
            "from margin.services.search.qdrant_index import IndexWriter\n"
            "from margin.services.search.rebuild import rebuild_index\n"
            "from margin.settings import Settings\n"
            "from margin.storage.database import open_database\n"
            "from margin.storage.files import FileStore\n"
            "async def main():\n"
            f"    pool = await open_database({test_database_url!r})\n"
            f"    client = AsyncQdrantClient(url={qdrant_url!r})\n"
            "    s = Settings.from_env()\n"
            f"    eng = Engine(pool=pool, files=FileStore(Path({str(tmp_path)!r})), "
            f"settings=s, qdrant=client, writer=IndexWriter(client, {alias_name!r}), "
            f"alias_name={alias_name!r})\n"
            f"    def hook(stage):\n"
            f"        if stage == {crash_at!r}:\n"
            "            os._exit(1)\n"
            "    await rebuild_index(eng, crash_hook=hook)\n"
            "asyncio.run(main())\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            cwd=ROOT,
            env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        )
        assert proc.returncode != 0

        if crash_at == "after_alias_switch":
            active = await collections.ensure_collection(
                db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
            )
            assert active == await collections.find_alias_target(client, alias_name)
        else:
            res = await rebuild_index(engine)
            assert res.collection == await collections.find_alias_target(client, alias_name)

        index = QdrantIndex(db_pool, client, alias_name)
        hits = await index.dense_search(SearchScope(LibraryScope(lib_id)), [1.0] + [0.0] * 767, 5)
        assert [h["document_id"] for h in hits] == [str(doc.document_id)]


@pytest.mark.asyncio
async def test_switch_is_refused_when_entries_differ(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, orig_col = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-refuse-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "mismatch test")

        async def wrong_count(_client, _col, version_ids=None):
            return 999 if version_ids is None else 0

        monkeypatch.setattr(rebuild_mod, "count_live_points", wrong_count)
        with pytest.raises(RuntimeError, match="refused to switch"):
            await rebuild_index(engine)
        assert await collections.find_alias_target(client, alias_name) == orig_col


@pytest.mark.asyncio
async def test_rebuild_rejects_model_change_and_concurrent_rebuild_and_check_index(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, col_name = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-chk-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "check me")

        ok_res = await check_index(engine)
        assert ok_res.ok is True

        await client.delete(collection_name=col_name, points_selector=[point_id(doc.version_id, 0)])
        bad_res = await check_index(engine)
        assert bad_res.ok is False
        assert str(doc.version_id) in bad_res.missing_versions

        # Concurrent rebuild refused via REBUILD_LOCK_ID.
        async with db_pool.acquire() as lock_conn:
            await lock_conn.execute("SELECT pg_advisory_lock($1)", rebuild_mod.REBUILD_LOCK_ID)
            try:
                with pytest.raises(RuntimeError, match="already running"):
                    await rebuild_index(engine)
            finally:
                await lock_conn.execute(
                    "SELECT pg_advisory_unlock($1)", rebuild_mod.REBUILD_LOCK_ID
                )

        # Embedding model mismatch refused.
        with monkeypatch.context() as patch:
            patch.setattr(rebuild_mod, "get_model_name", lambda _role: "different-embed-model")
            with pytest.raises(RuntimeError, match="imported again"):
                await rebuild_index(engine)

        # Non-model profile difference succeeds even if active collection is missing in Qdrant.
        await db_pool.execute(
            "UPDATE index_collections SET profile = "
            "jsonb_set(profile, '{chunking}', '\"tokens-256\"') WHERE name = $1",
            col_name,
        )
        await client.delete_collection(col_name)
        res = await rebuild_index(engine)
        assert res.versions >= 1
        assert (
            json.loads(
                await db_pool.fetchval(
                    "SELECT profile::text FROM index_collections WHERE name = $1", res.collection
                )
            )["chunking"]
            == "chars-4000"
        )


class _Died(BaseException):
    """Ends an import the way a killed worker would: nothing records it."""


@pytest.mark.asyncio
async def test_an_import_stopped_between_live_and_published_does_not_block_rebuild_or_check(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-half-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "published")
        # A rebuild under way: the import below writes its points to this collection too.
        building = f"{alias_name}_88"
        await collections.create_qdrant_collection(client, building)
        await db_pool.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            building,
            json.dumps(collections.expected_profile("nomic-embed-text:latest")),
        )
        await accept_upload(engine, LibraryScope(lib_id), Upload(_chunks(b"half done"), "h.txt"))
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None

        def die(stage: str) -> None:
            if stage == "after_live":
                raise _Died

        with pytest.raises(_Died):
            await run_import(engine, job, embed_fn=_ok_embed, crash_hook=die)

        assert (await check_index(engine)).ok
        res = await rebuild_index(engine)
        assert res.collection == building
        assert await collections.find_alias_target(client, alias_name) == building


@pytest.mark.asyncio
async def test_documents_imported_during_the_copy_are_caught_up_before_the_lock(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-catch-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        monkeypatch.setattr(rebuild_mod, "CATCH_UP_OVERLAP", timedelta(0))
        real_clean_up = rebuild_mod._remove_stale_versions
        added = []

        async def clean_up_then_import(build):
            # After both copy passes, before the switch.
            await real_clean_up(build)
            added.append(
                await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "late")
            )

        compared_under_lock = 0
        real_compare = rebuild_mod._compare_under_lock

        async def counting_compare(build, conn, since):
            nonlocal compared_under_lock
            published, _ = await rebuild_mod.fetch_changed_documents_since(conn, since)
            compared_under_lock += len(published)
            return await real_compare(build, conn, since)

        monkeypatch.setattr(rebuild_mod, "_remove_stale_versions", clean_up_then_import)
        monkeypatch.setattr(rebuild_mod, "_compare_under_lock", counting_compare)
        res = await rebuild_index(engine)

        assert compared_under_lock == 0
        assert len(await client.retrieve(res.collection, [point_id(added[0].version_id, 0)])) == 1


@pytest.mark.asyncio
async def test_check_names_versions_with_hidden_or_stray_points(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, col_name = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-name-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        hidden = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "hidden")
        stray = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "stray")
        await client.set_payload(
            col_name, payload={"live": False}, points=[point_id(hidden.version_id, 0)]
        )
        # Gone from Postgres with no delete job left to remove the points.
        await db_pool.execute(
            "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1", stray.document_id
        )

        result = await check_index(engine)

        assert result.missing_versions == [str(hidden.version_id)]
        assert result.stray_versions == [str(stray.version_id)]
        assert not result.ok


@pytest.mark.asyncio
async def test_rebuild_deletes_only_its_own_abandoned_collections(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        retired, unregistered = f"{alias_name}_70", f"{alias_name}_71"
        foreign = f"{alias_name}_other_1"
        for name in (retired, unregistered, foreign):
            await collections.create_qdrant_collection(client, name)
        await db_pool.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'retired', $2::jsonb)",
            retired,
            json.dumps(collections.expected_profile("nomic-embed-text:latest")),
        )
        try:
            await rebuild_index(engine)

            assert not await client.collection_exists(retired)
            assert not await client.collection_exists(unregistered)
            assert await client.collection_exists(foreign)
        finally:
            await client.delete_collection(foreign)


@pytest.mark.asyncio
async def test_the_queries_of_a_rebuild_have_indexes(db_pool: asyncpg.Pool) -> None:
    rows = await db_pool.fetch("SELECT indexname FROM pg_indexes")
    assert {
        "documents_published_version_idx",
        "documents_deleted_at_idx",
        "versions_created_at_idx",
        "versions_superseded_at_idx",
        "versions_importing_idx",
        "jobs_finished_at_idx",
    } <= {row["indexname"] for row in rows}


@pytest.mark.asyncio
async def test_rebuild_does_not_delete_points_of_importing_version_before_publish(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-r1-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        accepted = await accept_upload(
            engine, LibraryScope(lib_id), Upload(_chunks(b"importing before publish"), "r1.txt")
        )
        job = await jobs.claim(db_pool, IMPORT_LEASE)
        assert job is not None
        building = f"{alias_name}_88"
        await collections.create_qdrant_collection(client, building)
        await db_pool.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            building,
            json.dumps(collections.expected_profile("nomic-embed-text:latest")),
        )
        assert engine.writer is not None
        writer = engine.writer
        orig_publish = writer.publish

        async def clean_up_then_publish(conn, version):
            # The import has checked for missing points and not yet set them live.
            await rebuild_mod._remove_stale_versions(
                rebuild_mod._Build(engine, client, writer, building, noop_report)
            )
            await orig_publish(conn, version)

        writer.publish = clean_up_then_publish  # type: ignore[method-assign]
        await run_import(engine, job, embed_fn=_ok_embed)

        points = await client.retrieve(
            collection_name=building, ids=[point_id(accepted.version_id, 0)]
        )
        assert [point.payload["live"] for point in points] == [True]


@pytest.mark.asyncio
async def test_rebuild_finishes_when_documents_are_deleted_during_switch(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-r2-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        keep = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "keep me")
        victims = [
            await _seed_published(
                db_pool, client, alias_name, tmp_path, lib_id, f"delete me {number}"
            )
            # One before each attempt.
            for number in range(rebuild_mod.MAX_SWITCH_ATTEMPTS)
        ]
        remaining = list(victims)
        real_catch_up = rebuild_mod._catch_up

        async def catch_up_then_delete(*args):
            # Runs before every attempt: after the catch-up, before the exclusive lock.
            since = await real_catch_up(*args)
            await db_pool.execute(
                "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
                remaining.pop(0).document_id,
            )
            return since

        monkeypatch.setattr(rebuild_mod, "_catch_up", catch_up_then_delete)
        res = await rebuild_index(engine)
        gone = victims[0]
        assert (
            await client.retrieve(
                collection_name=res.collection, ids=[point_id(gone.version_id, 0)]
            )
            == []
        )
        assert (
            len(
                await client.retrieve(
                    collection_name=res.collection, ids=[point_id(keep.version_id, 0)]
                )
            )
            == 1
        )


@pytest.mark.asyncio
async def test_rebuild_repairs_count_mismatch_on_full_pass_before_next_attempt(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, _ = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-r3-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "repair count")
        # Older than the overlap, so the catch-up under the lock doesn't look at it.
        await db_pool.execute(
            "UPDATE versions SET created_at = clock_timestamp() - interval '1 hour' WHERE id = $1",
            doc.version_id,
        )
        await db_pool.execute(
            "UPDATE jobs SET finished_at = clock_timestamp() - interval '1 hour' "
            "WHERE version_id = $1",
            doc.version_id,
        )

        orig_count = rebuild_mod.count_live_points
        calls = 0

        async def delete_point_once(cli, col, version_ids=None):
            nonlocal calls
            if version_ids is None:
                calls += 1
                if calls == 1:
                    await cli.delete(
                        collection_name=col, points_selector=[point_id(doc.version_id, 0)]
                    )
            return await orig_count(cli, col, version_ids)

        monkeypatch.setattr(rebuild_mod, "count_live_points", delete_point_once)
        res = await rebuild_index(engine)
        assert calls >= 2
        assert (
            len(
                await client.retrieve(
                    collection_name=res.collection, ids=[point_id(doc.version_id, 0)]
                )
            )
            == 1
        )


@pytest.mark.asyncio
async def test_interrupted_rebuild_after_alias_switch_with_profile_change_keeps_live_collection(
    db_pool: asyncpg.Pool,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services.search import rebuild as rebuild_mod

    async with asyncio.timeout(30):
        client, alias_name, old_col = qdrant_env
        lib_id = await libraries.create(db_pool, f"reb-r5-{uuid4().hex[:6]}")
        engine = make_engine(db_pool, client, alias_name, tmp_path)
        doc = await _seed_published(db_pool, client, alias_name, tmp_path, lib_id, "aliased live")

        new_col = f"{alias_name}_99"
        await collections.create_qdrant_collection(client, new_col)
        old_prof = collections.expected_profile("nomic-embed-text:latest")
        old_prof["chunking"] = "tokens-256"
        await db_pool.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            new_col,
            json.dumps(old_prof),
        )
        await collections.set_alias(client, alias_name, new_col, replace_existing=True)

        searched_during_copy: list[str | None] = []
        real_copy = rebuild_mod._copy_all_published

        async def record_alias_then_copy(*args):
            searched_during_copy.append(await collections.find_alias_target(client, alias_name))
            return await real_copy(*args)

        monkeypatch.setattr(rebuild_mod, "_copy_all_published", record_alias_then_copy)
        res = await rebuild_index(engine)
        # The collection searches use stays until the switch, and is the one retired.
        assert searched_during_copy[0] == new_col
        assert res.retired == new_col
        assert res.collection != new_col
        assert await collections.find_alias_target(client, alias_name) == res.collection
        assert old_col != res.collection
        index = QdrantIndex(db_pool, client, alias_name)
        hits = await index.dense_search(SearchScope(LibraryScope(lib_id)), [1.0] + [0.0] * 767, 5)
        assert [h["document_id"] for h in hits] == [str(doc.document_id)]
