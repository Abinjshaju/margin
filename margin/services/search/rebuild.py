"""Zero-downtime index rebuild and read-only index consistency check."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from margin.engine import Engine
from margin.imports.importing.common import DocumentDeleted, passages_with_vectors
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
from margin.services.search.qdrant_index import SCROLL_PAGE_SIZE, IndexWriter, VersionTarget
from margin.storage.locks import lock_document_for_share
from margin.storage.rebuild import (
    PublishedVersionRow,
    fetch_changed_documents_since,
    fetch_published_page,
    published_passage_total,
)

logger = logging.getLogger(__name__)

REBUILD_LOCK_ID = 7_421_905
DOC_PAGE_SIZE = 100
PASSAGE_BATCH_SIZE = 128
MAX_SWITCH_ATTEMPTS = 5
MAX_CHECK_REPORTED = 20

ReportFn = Callable[[str], None]
CrashHook = Callable[[str], None]


def _noop_report(_message: str) -> None:
    pass


def _hit(hook: CrashHook | None, stage: str) -> None:
    if hook is not None:
        hook(stage)


@dataclass(frozen=True)
class RebuildResult:
    collection: str
    versions: int
    passages: int
    retired: str | None


@dataclass(frozen=True)
class CheckResult:
    collection: str
    checked_versions: int
    missing_versions: list[str]
    expected_passages: int
    actual_passages: int

    @property
    def ok(self) -> bool:
        return not self.missing_versions and self.expected_passages == self.actual_passages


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


async def _prepare_building_collection(
    engine: Engine,
    client: AsyncQdrantClient,
    alias_name: str,
    expected: dict[str, Any],
    report: ReportFn,
) -> tuple[str, str | None, bool]:
    prefix = f"{alias_name}_"
    vector_size = int(expected["vector_size"])
    async with engine.pool.acquire() as conn, conn.transaction():
        await lock_collections_exclusive(conn)
        alias_target = await find_alias_target(client, alias_name)
        active_row = await follow_existing_alias(conn, prefix, alias_target)

        newest = await conn.fetchrow(
            "SELECT profile FROM index_collections WHERE starts_with(name, $1) "
            "ORDER BY created_at DESC LIMIT 1",
            prefix,
        )
        if newest is not None:
            _check_vector_compatibility(_parse_profile(newest["profile"]), expected)

        retired_name: str | None = str(active_row["name"]) if active_row is not None else None
        if retired_name is not None:
            async with qdrant_call():
                if not await client.collection_exists(retired_name):
                    await conn.execute(
                        "UPDATE index_collections SET state = 'retired' WHERE name = $1",
                        retired_name,
                    )
                    retired_name = None

        building_row = await conn.fetchrow(
            "SELECT name, profile FROM index_collections "
            "WHERE state = 'building' AND starts_with(name, $1) "
            "ORDER BY created_at DESC LIMIT 1",
            prefix,
        )
        if building_row is not None:
            b_name = str(building_row["name"])
            b_profile = _parse_profile(building_row["profile"])
            async with qdrant_call():
                exists = await client.collection_exists(b_name)
            if b_profile == expected and exists:
                report(f"Resuming building collection {b_name}")
                return b_name, retired_name, True
            await conn.execute(
                "UPDATE index_collections SET state = 'retired' WHERE name = $1", b_name
            )
            if exists and b_name != alias_target:
                async with qdrant_call():
                    await client.delete_collection(b_name)

        new_name = await next_collection_name(conn, client, prefix)
        await create_qdrant_collection(client, new_name, vector_size)
        await conn.execute(
            "INSERT INTO index_collections (name, state, profile) "
            "VALUES ($1, 'building', $2::jsonb)",
            new_name,
            json.dumps(expected),
        )
        report(f"Created building collection {new_name}")
        return new_name, retired_name, False


async def _copy_version_to_collection(
    engine: Engine,
    writer: IndexWriter,
    row: PublishedVersionRow,
    collection: str,
) -> int:
    """Copy missing passages of one published version into `collection` and set live=true."""
    written = 0
    async with engine.pool.acquire() as conn, conn.transaction():
        if not await lock_document_for_share(conn, row.document_id):
            return 0
        current_pub = await conn.fetchval(
            "SELECT published_version_id FROM documents WHERE id = $1", row.document_id
        )
        if current_pub != row.version_id:
            return 0

        target = VersionTarget(
            library_id=row.library_id,
            document_id=row.document_id,
            version_id=row.version_id,
            access=row.access,
            passage_count=row.passage_count,
        )
        missing = await writer.missing(conn, target, collections=[collection])
        for start in range(0, len(missing), PASSAGE_BATCH_SIZE):
            batch_pos = missing[start : start + PASSAGE_BATCH_SIZE]
            try:
                positions, texts, vecs = await passages_with_vectors(
                    conn, row.version_id, batch_pos
                )
            except DocumentDeleted:
                return 0
            await writer.write(
                conn, target, texts, vecs, positions=positions, collections=[collection]
            )
            written += len(positions)
        await writer.publish(conn, target, collections=[collection])
    return written


async def _copy_all_published(
    engine: Engine, writer: IndexWriter, collection: str, report: ReportFn
) -> tuple[int, int]:
    versions_copied = 0
    passages_copied = 0
    after_id: UUID | None = None
    while True:
        page = await fetch_published_page(engine.pool, after_id, DOC_PAGE_SIZE)
        if not page:
            break
        for row in page:
            passages_copied += await _copy_version_to_collection(engine, writer, row, collection)
            versions_copied += 1
            if versions_copied % 50 == 0:
                report(f"Copied {versions_copied} versions ({passages_copied} passages)")
        after_id = page[-1].document_id
    return versions_copied, passages_copied


async def _remove_stale_versions(engine: Engine, writer: IndexWriter, collection: str) -> None:
    """Remove any points in `collection` whose version is no longer published and non-deleted."""
    assert engine.qdrant is not None
    client = engine.qdrant
    offset: int | str | UUID | None = None
    checked: set[UUID] = set()
    stale: list[UUID] = []

    async with qdrant_call():
        while True:
            records, offset = await client.scroll(
                collection_name=collection,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=["version_id"],
                with_vectors=False,
            )
            batch_ids: list[UUID] = []
            for rec in records:
                if rec.payload and "version_id" in rec.payload:
                    vid = UUID(str(rec.payload["version_id"]))
                    if vid not in checked:
                        checked.add(vid)
                        batch_ids.append(vid)
            if batch_ids:
                keep_rows = await engine.pool.fetch(
                    """
                    SELECT v.id AS vid
                    FROM versions v
                    JOIN documents d ON d.id = v.document_id
                    WHERE v.id = ANY($1::uuid[])
                      AND d.deleted_at IS NULL
                      AND (d.published_version_id = v.id OR v.state = 'importing')
                    """,
                    batch_ids,
                )
                keep_set = {r["vid"] for r in keep_rows}
                stale.extend(vid for vid in batch_ids if vid not in keep_set)
            if offset is None:
                break

    if stale:
        async with engine.pool.acquire() as conn, conn.transaction():
            await writer.remove(conn, stale, collections=[collection])


async def _live_point_count(client: AsyncQdrantClient, collection: str) -> int:
    live_filter = models.Filter(
        must=[models.FieldCondition(key="live", match=models.MatchValue(value=True))]
    )
    async with qdrant_call():
        res = await client.count(collection_name=collection, count_filter=live_filter, exact=True)
    return int(res.count)


async def _verify_and_switch(
    engine: Engine,
    writer: IndexWriter,
    client: AsyncQdrantClient,
    alias_name: str,
    building_name: str,
    since_ts: datetime,
    crash_hook: CrashHook | None,
    report: ReportFn,
) -> None:
    prefix = f"{alias_name}_"
    overlap = timedelta(minutes=5)
    for attempt in range(1, MAX_SWITCH_ATTEMPTS + 1):
        to_repair: list[PublishedVersionRow] = []
        count_mismatch = False
        mismatch_detail = ""
        next_since = since_ts

        async with engine.pool.acquire() as conn, conn.transaction():
            await lock_collections_exclusive(conn)
            published_recent, gone_recent = await fetch_changed_documents_since(
                conn, since_ts - overlap
            )
            if gone_recent:
                await writer.remove(conn, gone_recent, collections=[building_name])

            for row in published_recent:
                target = VersionTarget(
                    library_id=row.library_id,
                    document_id=row.document_id,
                    version_id=row.version_id,
                    access=row.access,
                    passage_count=row.passage_count,
                )
                if await writer.missing(conn, target, collections=[building_name]):
                    to_repair.append(row)

            expected_total = await published_passage_total(conn)
            actual_total = await _live_point_count(client, building_name)
            next_since = await conn.fetchval("SELECT clock_timestamp()")

            if to_repair:
                mismatch_detail = f"{len(to_repair)} version(s) missing points"
            elif expected_total != actual_total:
                count_mismatch = True
                mismatch_detail = f"expected {expected_total} live passages, found {actual_total}"
            else:
                _hit(crash_hook, "before_alias_switch")
                alias_target = await find_alias_target(client, alias_name)
                await set_alias(
                    client,
                    alias_name,
                    building_name,
                    replace_existing=alias_target is not None,
                )
                _hit(crash_hook, "after_alias_switch")
                await conn.execute(
                    "UPDATE index_collections SET state = 'retired' "
                    "WHERE state = 'active' AND starts_with(name, $1)",
                    prefix,
                )
                await conn.execute(
                    "UPDATE index_collections SET state = 'active' WHERE name = $1",
                    building_name,
                )
                return

        report(
            f"Verify mismatch on attempt {attempt}/{MAX_SWITCH_ATTEMPTS}: "
            f"{mismatch_detail}; repairing"
        )
        since_ts = next_since
        for row in to_repair:
            await _copy_version_to_collection(engine, writer, row, building_name)
        if count_mismatch:
            await _copy_all_published(engine, writer, building_name, _noop_report)
        await _remove_stale_versions(engine, writer, building_name)

    raise RuntimeError(
        f"Index rebuild refused to switch after {MAX_SWITCH_ATTEMPTS} attempts: {mismatch_detail}"
    )


async def rebuild_index(
    engine: Engine,
    report: ReportFn = _noop_report,
    *,
    crash_hook: CrashHook | None = None,
) -> RebuildResult:
    """Rebuild the active Qdrant collection from Postgres without interrupting searches."""
    assert engine.qdrant is not None
    assert engine.writer is not None
    client = engine.qdrant
    writer = engine.writer
    alias_name = engine.alias_name

    lock_conn = await engine.pool.acquire()
    try:
        acquired = await lock_conn.fetchval("SELECT pg_try_advisory_lock($1)", REBUILD_LOCK_ID)
        if not acquired:
            raise RuntimeError("Another index rebuild is already running.")
        try:
            model_name = get_model_name("embedding")
            expected = expected_profile(model_name, DEFAULT_VECTOR_SIZE)
            building_name, retired_name, resumed = await _prepare_building_collection(
                engine, client, alias_name, expected, report
            )
            since_ts: datetime = await engine.pool.fetchval("SELECT clock_timestamp()")
            versions_copied, passages_copied = await _copy_all_published(
                engine, writer, building_name, report
            )
            await _copy_all_published(engine, writer, building_name, _noop_report)
            await _remove_stale_versions(engine, writer, building_name)
            await _verify_and_switch(
                engine, writer, client, alias_name, building_name, since_ts, crash_hook, report
            )
            async with qdrant_call():
                await client.query_points(
                    collection_name=alias_name,
                    query=[0.0] * DEFAULT_VECTOR_SIZE,
                    using="dense",
                    limit=1,
                )
            if retired_name is not None and retired_name != building_name:
                async with qdrant_call():
                    if await client.collection_exists(retired_name):
                        await client.delete_collection(retired_name)
            report(f"Switched alias {alias_name} to {building_name}")
            return RebuildResult(
                collection=building_name,
                versions=versions_copied,
                passages=passages_copied,
                retired=retired_name,
            )
        finally:
            await lock_conn.execute("SELECT pg_advisory_unlock($1)", REBUILD_LOCK_ID)
    finally:
        await engine.pool.release(lock_conn)


async def check_index(engine: Engine, report: ReportFn = _noop_report) -> CheckResult:
    """Compare published documents in Postgres with the active Qdrant collection."""
    assert engine.qdrant is not None
    assert engine.writer is not None
    client = engine.qdrant
    writer = engine.writer
    alias_name = engine.alias_name

    target_col = await find_alias_target(client, alias_name)
    if target_col is None:
        raise RuntimeError(f"Search index alias {alias_name!r} is missing.")

    checked = 0
    missing_versions: list[str] = []
    after_id: UUID | None = None
    while True:
        page = await fetch_published_page(engine.pool, after_id, DOC_PAGE_SIZE)
        if not page:
            break
        for row in page:
            checked += 1
            target = VersionTarget(
                library_id=row.library_id,
                document_id=row.document_id,
                version_id=row.version_id,
                access=row.access,
                passage_count=row.passage_count,
            )
            async with engine.pool.acquire() as conn, conn.transaction():
                gaps = await writer.missing(conn, target, collections=[target_col])
            if gaps and len(missing_versions) < MAX_CHECK_REPORTED:
                missing_versions.append(str(row.version_id))
        after_id = page[-1].document_id

    expected_total = await published_passage_total(engine.pool)
    actual_total = await _live_point_count(client, target_col)
    report(
        f"Checked {checked} versions in {target_col}: "
        f"expected {expected_total} passages, found {actual_total}"
    )
    return CheckResult(
        collection=target_col,
        checked_versions=checked,
        missing_versions=missing_versions,
        expected_passages=expected_total,
        actual_passages=actual_total,
    )
