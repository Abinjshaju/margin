"""Publishing phase: mark Qdrant points live and switch published_version_id."""

from __future__ import annotations

from uuid import UUID

from margin.engine import Engine
from margin.imports.importing.common import (
    CrashHook,
    DocumentDeleted,
    VersionInfo,
    hit_hook,
    locked_doc_tx,
    passages_with_vectors,
)
from margin.services.search.qdrant_index import IndexWriter, VersionTarget
from margin.storage import jobs
from margin.storage.jobs import ClaimedJob


async def publish_version(
    engine: Engine,
    writer: IndexWriter,
    job: ClaimedJob,
    info: VersionInfo,
    target: VersionTarget,
    *,
    crash_hook: CrashHook | None,
) -> None:
    async with locked_doc_tx(engine, job, info.document_id) as conn:
        remaining = await writer.missing(conn, target)
        if remaining:
            positions, texts, vecs = await passages_with_vectors(conn, target.version_id, remaining)
            await writer.write(conn, target, texts, vecs, positions=positions)
        await writer.publish(conn, target)

    hit_hook(crash_hook, "after_live")

    async with engine.pool.acquire() as conn, conn.transaction():
        await jobs.require_claim(conn, job)
        doc_row = await conn.fetchrow(
            "SELECT published_version_id, deleted_at FROM documents WHERE id = $1 FOR UPDATE",
            info.document_id,
        )
        if doc_row is None or doc_row["deleted_at"] is not None:
            raise DocumentDeleted

        pub_id: UUID | None = doc_row["published_version_id"]
        pub_number = 0
        if pub_id is not None:
            val = await conn.fetchval("SELECT number FROM versions WHERE id = $1", pub_id)
            pub_number = int(val or 0)

        if pub_id is not None and pub_number > info.number:
            await conn.execute(
                "UPDATE versions SET state = 'superseded', "
                "superseded_at = COALESCE(superseded_at, clock_timestamp()) WHERE id = $1",
                info.version_id,
            )
        else:
            await conn.execute(
                "UPDATE versions SET state = 'superseded', "
                "superseded_at = COALESCE(superseded_at, clock_timestamp()) "
                "WHERE document_id = $1 AND number < $2 "
                "AND state <> 'importing' AND state <> 'superseded'",
                info.document_id,
                info.number,
            )
            await conn.execute("UPDATE versions SET state = 'ready' WHERE id = $1", info.version_id)
            await conn.execute(
                "UPDATE documents SET published_version_id = $2 WHERE id = $1",
                info.document_id,
                info.version_id,
            )
        await jobs.finish(conn, job)
