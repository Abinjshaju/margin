"""Read-only comparison of the published documents with the search collection."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID

from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.reporting import ReportFn, noop_report
from margin.services.search.collections import find_alias_target
from margin.services.search.qdrant_index import count_live_points, scroll_version_ids
from margin.storage.rebuild import (
    PublishedVersionRow,
    fetch_published_page,
    lock_published_version,
    published_passage_total,
    versions_that_may_have_points,
)

DOC_PAGE_SIZE = 100
MAX_CHECK_REPORTED = 20


@dataclass(frozen=True)
class CheckResult:
    collection: str
    checked_versions: int
    # Published versions without all their passages searchable.
    missing_versions: list[str]
    # Versions with points that should have none.
    stray_versions: list[str]
    expected_passages: int
    actual_passages: int

    @property
    def ok(self) -> bool:
        # The totals move while imports and deletes run, so only named versions count.
        return not self.missing_versions and not self.stray_versions


async def _published_versions(engine: Engine) -> AsyncIterator[PublishedVersionRow]:
    after_id: UUID | None = None
    while True:
        page = await fetch_published_page(engine.pool, after_id, DOC_PAGE_SIZE)
        if not page:
            return
        for row in page:
            yield row
        after_id = page[-1].document_id


async def _lacks_points(
    engine: Engine, client: AsyncQdrantClient, collection: str, row: PublishedVersionRow
) -> bool:
    if await count_live_points(client, collection, [row.version_id]) == row.passage_count:
        return False
    # Count again with replace and delete held off, so a change under way isn't reported.
    async with engine.pool.acquire() as conn, conn.transaction():
        if not await lock_published_version(conn, row.document_id, row.version_id):
            return False
        return await count_live_points(client, collection, [row.version_id]) != row.passage_count


async def _stray_versions(engine: Engine, client: AsyncQdrantClient, collection: str) -> list[str]:
    stray: list[str] = []
    async for batch in scroll_version_ids(client, collection):
        expected = await versions_that_may_have_points(engine.pool, batch)
        for version_id in batch:
            if version_id in expected:
                continue
            # A delete job or the sweep may have removed them since they were read.
            if await count_live_points(client, collection, [version_id]):
                stray.append(str(version_id))
        if len(stray) >= MAX_CHECK_REPORTED:
            break
    return stray[:MAX_CHECK_REPORTED]


async def check_index(engine: Engine, report: ReportFn = noop_report) -> CheckResult:
    """Name the versions on which Postgres and the active Qdrant collection disagree."""
    client = engine.qdrant
    assert client is not None
    collection = await find_alias_target(client, engine.alias_name)
    if collection is None:
        raise RuntimeError(f"Search index alias {engine.alias_name!r} is missing.")

    checked = 0
    missing: list[str] = []
    async for row in _published_versions(engine):
        checked += 1
        if len(missing) < MAX_CHECK_REPORTED and await _lacks_points(
            engine, client, collection, row
        ):
            missing.append(str(row.version_id))
    stray = await _stray_versions(engine, client, collection)

    expected_total = await published_passage_total(engine.pool)
    actual_total = await count_live_points(client, collection)
    report(
        f"Checked {checked} versions in {collection}: "
        f"expected {expected_total} passages, found {actual_total}"
    )
    return CheckResult(collection, checked, missing, stray, expected_total, actual_total)
