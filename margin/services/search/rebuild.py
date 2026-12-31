"""Zero-downtime index rebuild: copy, catch up, compare under the lock and switch."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.reporting import ReportFn, noop_report
from margin.services.providers import get_model_name
from margin.services.search.collections import (
    DEFAULT_VECTOR_SIZE,
    create_qdrant_collection,
    expected_profile,
    find_alias_target,
    follow_existing_alias,
    lock_collections_exclusive,
    next_collection_name,
    set_alias,
)
from margin.services.search.qdrant_errors import qdrant_call
from margin.services.search.qdrant_index import (
    IndexWriter,
    VersionTarget,
    count_live_points,
    scroll_version_ids,
)
from margin.storage.passages import DocumentDeleted, passages_with_vectors
from margin.storage.rebuild import (
    PublishedVersionRow,
    fetch_changed_documents_since,
    fetch_importing_version_page,
    fetch_published_page,
    lock_published_version,
    published_passage_total,
)

logger = logging.getLogger(__name__)

REBUILD_LOCK_ID = 7_421_905
DOC_PAGE_SIZE = 100
PASSAGE_BATCH_SIZE = 128
VERSION_BATCH_SIZE = 500
MAX_SWITCH_ATTEMPTS = 5
# Rows stamped before a time was read can commit after it, so every look back reaches further.
CATCH_UP_OVERLAP = timedelta(minutes=5)
# Catch-up without the lock ends when a round finds this little, or after this many rounds.
CATCH_UP_SMALL_ROUND = 100
MAX_CATCH_UP_ROUNDS = 5

CrashHook = Callable[[str], None]
Conn = asyncpg.Connection | PoolConnectionProxy


@dataclass(frozen=True)
class RebuildResult:
    collection: str
    versions: int
    passages: int
    retired: str | None


@dataclass(frozen=True)
class _Build:
    """The collection being filled and what is needed to switch to it."""

    engine: Engine
    client: AsyncQdrantClient
    writer: IndexWriter
    collection: str
    report: ReportFn


@dataclass(frozen=True)
class _Difference:
    """Why the new collection can't be switched to yet."""

    to_repair: list[PublishedVersionRow]
    expected: int
    actual: int

    def __str__(self) -> str:
        if self.to_repair:
            return f"{len(self.to_repair)} version(s) missing points"
        return f"expected {self.expected} live passages, found {self.actual}"


def _hit(hook: CrashHook | None, stage: str) -> None:
    if hook is not None:
        hook(stage)


def _target(row: PublishedVersionRow) -> VersionTarget:
    return VersionTarget(
        library_id=row.library_id,
        document_id=row.document_id,
        version_id=row.version_id,
        access=row.access,
        passage_count=row.passage_count,
    )


def _parse_profile(raw: Any) -> dict[str, Any]:
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def _check_vector_compatibility(stored: dict[str, Any], expected: dict[str, Any]) -> None:
    if stored.get("embedding_model") != expected.get("embedding_model") or stored.get(
        "vector_size"
    ) != expected.get("vector_size"):
        raise RuntimeError(
            f"Stored vectors use embedding_model={stored.get('embedding_model')!r} "
            f"(size {stored.get('vector_size')}), configured is "
            f"{expected.get('embedding_model')!r} (size {expected.get('vector_size')}); "
            "documents must be imported again."
        )


async def _require_compatible_vectors(conn: Conn, prefix: str, expected: dict[str, Any]) -> None:
    newest = await conn.fetchrow(
        "SELECT profile FROM index_collections WHERE starts_with(name, $1) "
        "ORDER BY created_at DESC LIMIT 1",
        prefix,
    )
    if newest is not None:
        _check_vector_compatibility(_parse_profile(newest["profile"]), expected)


async def _drop_old_collections(
    conn: Conn, client: AsyncQdrantClient, prefix: str, alias_target: str | None, report: ReportFn
) -> None:
    """Delete what an interrupted rebuild left behind: retired and never registered collections."""
    rows = await conn.fetch(
        "SELECT name, state FROM index_collections WHERE starts_with(name, $1)", prefix
    )
    states = {str(row["name"]): str(row["state"]) for row in rows}
    ours = re.compile(rf"{re.escape(prefix)}\d+")
    async with qdrant_call():
        for collection in (await client.get_collections()).collections:
            name = collection.name
            if name == alias_target or not ours.fullmatch(name):
                continue
            if states.get(name, "retired") == "retired":
                await client.delete_collection(name)
                report(f"Deleted old collection {name}")


async def _active_collection(
    conn: Conn, client: AsyncQdrantClient, prefix: str, alias_target: str | None
) -> str | None:
    """Return the collection searches use, retiring a registry row Qdrant no longer has."""
    row = await follow_existing_alias(conn, prefix, alias_target)
    if row is None:
        return None
    name = str(row["name"])
    async with qdrant_call():
        if await client.collection_exists(name):
            return name
    await conn.execute("UPDATE index_collections SET state = 'retired' WHERE name = $1", name)
    return None


async def _resumable_collection(
    conn: Conn, client: AsyncQdrantClient, prefix: str, expected: dict[str, Any]
) -> str | None:
    """Return a half-built collection worth continuing; drop one built for other settings."""
    row = await conn.fetchrow(
        "SELECT name, profile FROM index_collections "
        "WHERE state = 'building' AND starts_with(name, $1) "
        "ORDER BY created_at DESC LIMIT 1",
        prefix,
    )
    if row is None:
        return None
    name = str(row["name"])
    async with qdrant_call():
        exists = await client.collection_exists(name)
    if exists and _parse_profile(row["profile"]) == expected:
        return name
    await conn.execute("UPDATE index_collections SET state = 'retired' WHERE name = $1", name)
    if exists:
        async with qdrant_call():
            await client.delete_collection(name)
    return None


async def _prepare_building_collection(
    engine: Engine,
    client: AsyncQdrantClient,
    expected: dict[str, Any],
    report: ReportFn,
) -> tuple[str, str | None]:
    """Return the collection to fill and the one it will replace."""
    prefix = f"{engine.alias_name}_"
    async with engine.pool.acquire() as conn, conn.transaction():
        await lock_collections_exclusive(conn)
        alias_target = await find_alias_target(client, engine.alias_name)
        retired = await _active_collection(conn, client, prefix, alias_target)
        await _require_compatible_vectors(conn, prefix, expected)
        await _drop_old_collections(conn, client, prefix, alias_target, report)

        building = await _resumable_collection(conn, client, prefix, expected)
        if building is not None:
            report(f"Resuming building collection {building}")
            return building, retired

        building = await next_collection_name(conn, client, prefix)
        await create_qdrant_collection(client, building, int(expected["vector_size"]))
        await conn.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            building,
            json.dumps(expected),
        )
        report(f"Created building collection {building}")
        return building, retired


async def _copy_version(build: _Build, row: PublishedVersionRow) -> int:
    """Copy the missing passages of one still published version and set it live."""
    writer, collections = build.writer, [build.collection]
    target = _target(row)
    written = 0
    async with build.engine.pool.acquire() as conn, conn.transaction():
        if not await lock_published_version(conn, row.document_id, row.version_id):
            return 0
        missing = await writer.missing(conn, target, collections=collections)
        for start in range(0, len(missing), PASSAGE_BATCH_SIZE):
            try:
                positions, texts, vecs = await passages_with_vectors(
                    conn, row.version_id, missing[start : start + PASSAGE_BATCH_SIZE]
                )
            except DocumentDeleted:
                return 0
            await writer.write(
                conn, target, texts, vecs, positions=positions, collections=collections
            )
            written += len(positions)
        await writer.publish(conn, target, collections=collections)
    return written


async def _copy_all_published(build: _Build, report: ReportFn = noop_report) -> tuple[int, int]:
    versions_copied = 0
    passages_copied = 0
    after_id: UUID | None = None
    while True:
        page = await fetch_published_page(build.engine.pool, after_id, DOC_PAGE_SIZE)
        if not page:
            return versions_copied, passages_copied
        for row in page:
            passages_copied += await _copy_version(build, row)
            versions_copied += 1
            if versions_copied % 50 == 0:
                report(f"Copied {versions_copied} versions ({passages_copied} passages)")
        after_id = page[-1].document_id


async def _remove_versions(build: _Build, conn: Conn, version_ids: Sequence[UUID]) -> None:
    for start in range(0, len(version_ids), VERSION_BATCH_SIZE):
        batch = version_ids[start : start + VERSION_BATCH_SIZE]
        await build.writer.remove(conn, batch, collections=[build.collection])


async def _remove_stale_versions(build: _Build) -> None:
    """Remove points whose version is neither published nor still being imported."""
    stale: list[UUID] = []
    async for batch in scroll_version_ids(build.client, build.collection):
        rows = await build.engine.pool.fetch(
            """
            SELECT v.id AS vid
            FROM versions v
            JOIN documents d ON d.id = v.document_id
            WHERE v.id = ANY($1::uuid[])
              AND d.deleted_at IS NULL
              AND (d.published_version_id = v.id OR v.state = 'importing')
            """,
            batch,
        )
        keep = {r["vid"] for r in rows}
        stale.extend(vid for vid in batch if vid not in keep)

    if stale:
        async with build.engine.pool.acquire() as conn, conn.transaction():
            await _remove_versions(build, conn, stale)


async def _catch_up(build: _Build, since: datetime) -> datetime:
    """Apply changes without the lock until few are left; return when the last round began."""
    for _round in range(MAX_CATCH_UP_ROUNDS):
        round_started: datetime = await build.engine.pool.fetchval("SELECT clock_timestamp()")
        published, gone = await fetch_changed_documents_since(
            build.engine.pool, since - CATCH_UP_OVERLAP
        )
        if gone:
            async with build.engine.pool.acquire() as conn, conn.transaction():
                await _remove_versions(build, conn, gone)
        for row in published:
            await _copy_version(build, row)
        since = round_started
        if len(published) + len(gone) <= CATCH_UP_SMALL_ROUND:
            break
    return since


async def _published_live_points(build: _Build, conn: Conn) -> int:
    """Count live points without those of imports between "live" and "published"."""
    total = await count_live_points(build.client, build.collection)
    after_id: UUID | None = None
    while True:
        importing = await fetch_importing_version_page(conn, after_id, VERSION_BATCH_SIZE)
        if not importing:
            return total
        total -= await count_live_points(build.client, build.collection, importing)
        after_id = importing[-1]


async def _compare_under_lock(build: _Build, conn: Conn, since: datetime) -> _Difference | None:
    """Compare what changed since `since`, then the totals; None means the two agree."""
    published, gone = await fetch_changed_documents_since(conn, since - CATCH_UP_OVERLAP)
    await _remove_versions(build, conn, gone)
    to_repair = [
        row
        for row in published
        if await build.writer.missing(conn, _target(row), collections=[build.collection])
    ]
    expected = await published_passage_total(conn)
    actual = await _published_live_points(build, conn)
    if not to_repair and expected == actual:
        return None
    return _Difference(to_repair, expected, actual)


async def _switch_alias(
    build: _Build, conn: Conn, alias_name: str, crash_hook: CrashHook | None
) -> None:
    _hit(crash_hook, "before_alias_switch")
    alias_target = await find_alias_target(build.client, alias_name)
    await set_alias(
        build.client, alias_name, build.collection, replace_existing=alias_target is not None
    )
    _hit(crash_hook, "after_alias_switch")
    await conn.execute(
        "UPDATE index_collections SET state = 'retired' "
        "WHERE state = 'active' AND starts_with(name, $1)",
        f"{alias_name}_",
    )
    await conn.execute(
        "UPDATE index_collections SET state = 'active' WHERE name = $1", build.collection
    )


async def _verify_and_switch(build: _Build, since: datetime, crash_hook: CrashHook | None) -> None:
    for attempt in range(1, MAX_SWITCH_ATTEMPTS + 1):
        since = await _catch_up(build, since)
        async with build.engine.pool.acquire() as conn, conn.transaction():
            await lock_collections_exclusive(conn)
            locked_at: datetime = await conn.fetchval("SELECT clock_timestamp()")
            difference = await _compare_under_lock(build, conn, since)
            if difference is None:
                await _switch_alias(build, conn, build.engine.alias_name, crash_hook)
                return

        build.report(
            f"Verify mismatch on attempt {attempt}/{MAX_SWITCH_ATTEMPTS}: {difference}; repairing"
        )
        since = locked_at
        for row in difference.to_repair:
            await _copy_version(build, row)
        if not difference.to_repair:
            await _copy_all_published(build)
        await _remove_stale_versions(build)

    raise RuntimeError(
        f"Index rebuild refused to switch after {MAX_SWITCH_ATTEMPTS} attempts: {difference}"
    )


async def _finish(build: _Build, retired: str | None) -> None:
    """Prove the alias answers, then delete the collection it left."""
    alias_name = build.engine.alias_name
    async with qdrant_call():
        await build.client.query_points(
            collection_name=alias_name,
            query=[0.0] * DEFAULT_VECTOR_SIZE,
            using="dense",
            limit=1,
        )
    if retired is not None and retired != build.collection:
        async with qdrant_call():
            if await build.client.collection_exists(retired):
                await build.client.delete_collection(retired)
    build.report(f"Switched alias {alias_name} to {build.collection}")


async def _rebuild(engine: Engine, report: ReportFn, crash_hook: CrashHook | None) -> RebuildResult:
    assert engine.qdrant is not None
    assert engine.writer is not None
    expected = expected_profile(get_model_name("embedding"), DEFAULT_VECTOR_SIZE)
    building, retired = await _prepare_building_collection(engine, engine.qdrant, expected, report)
    build = _Build(engine, engine.qdrant, engine.writer, building, report)
    since: datetime = await engine.pool.fetchval("SELECT clock_timestamp()")
    versions, passages = await _copy_all_published(build, report)
    await _copy_all_published(build)
    await _remove_stale_versions(build)
    await _verify_and_switch(build, since, crash_hook)
    await _finish(build, retired)
    return RebuildResult(building, versions, passages, retired)


async def _release_rebuild_lock(
    pool: asyncpg.Pool, lock_conn: PoolConnectionProxy, *, held: bool
) -> None:
    """Never raise: a lost connection has dropped the lock, and the real outcome matters more."""
    try:
        if held:
            await lock_conn.execute("SELECT pg_advisory_unlock($1)", REBUILD_LOCK_ID)
    except Exception:
        logger.warning("Could not unlock the rebuild lock", exc_info=True)
    # Release even then: the pool can't close while a connection is checked out.
    try:
        await pool.release(lock_conn)
    except Exception:
        logger.warning("Could not release the rebuild lock's connection", exc_info=True)


async def rebuild_index(
    engine: Engine,
    report: ReportFn = noop_report,
    *,
    crash_hook: CrashHook | None = None,
) -> RebuildResult:
    """Rebuild the active Qdrant collection from Postgres without interrupting searches."""
    lock_conn = await engine.pool.acquire()
    held = False
    try:
        held = bool(await lock_conn.fetchval("SELECT pg_try_advisory_lock($1)", REBUILD_LOCK_ID))
        if not held:
            raise RuntimeError("Another index rebuild is already running.")
        return await _rebuild(engine, report, crash_hook)
    finally:
        await _release_rebuild_lock(engine.pool, lock_conn, held=held)
