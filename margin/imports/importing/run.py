"""Top-level import job orchestration."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from uuid import UUID

import asyncpg

from margin.engine import Engine
from margin.imports.importing.common import (
    IMPORT_LEASE,
    CrashHook,
    EmbedFn,
    StorageIOError,
    VersionInfo,
)
from margin.imports.importing.embedding import ensure_vectors
from margin.imports.importing.errors import (
    MAX_UNEXPECTED_ATTEMPTS,
    fail_version_and_job,
    handle_import_error,
    is_document_deleted,
    record_db_outage,
)
from margin.imports.importing.indexing import ensure_indexed
from margin.imports.importing.publishing import publish_version
from margin.imports.importing.reading import ensure_passages
from margin.imports.lease import renew_lease
from margin.reading.sandbox import SANDBOX_TIMEOUT_SECONDS
from margin.services.providers import embed_texts
from margin.services.search.qdrant_index import IndexWriter, VersionTarget
from margin.storage import jobs
from margin.storage.database import is_db_outage
from margin.storage.jobs import ClaimedJob
from margin.storage.passages import DocumentDeleted

logger = logging.getLogger(__name__)


async def _load_version_info(pool: asyncpg.Pool, version_id: UUID) -> VersionInfo | None:
    row = await pool.fetchrow(
        """
        SELECT v.id, v.document_id, d.library_id, v.number, v.media_type,
               d.access, v.passage_count, d.deleted_at
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.id = $1
        """,
        version_id,
    )
    if row is None or row["deleted_at"] is not None:
        return None
    return VersionInfo(
        version_id=row["id"],
        document_id=row["document_id"],
        library_id=row["library_id"],
        number=int(row["number"]),
        media_type=row["media_type"],
        access=tuple(row["access"]),
        passage_count=int(row["passage_count"]),
    )


async def _cleanup_deleted_import(
    engine: Engine, job: ClaimedJob, version_id: UUID, stop: asyncio.Event | None
) -> None:
    try:
        if engine.writer is not None:
            async with engine.pool.acquire() as conn, conn.transaction():
                await jobs.require_claim(conn, job)
                await engine.writer.remove(conn, [version_id])
        try:
            await engine.files.delete(job.library_id, version_id)
        except OSError as exc:
            raise StorageIOError(str(exc)) from exc
        async with engine.pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await jobs.finish(conn, job)
    except Exception as exc:
        await handle_import_error(engine, job, version_id, exc, stop)


async def _execute_import(
    engine: Engine,
    writer: IndexWriter,
    job: ClaimedJob,
    *,
    embed_fn: EmbedFn,
    stop: asyncio.Event | None,
    crash_hook: CrashHook | None,
    read_timeout: float,
) -> None:
    assert job.version_id is not None
    info = await _load_version_info(engine.pool, job.version_id)
    if info is None:
        raise DocumentDeleted

    total_passages = await ensure_passages(
        engine, job, info, read_timeout=read_timeout, stop=stop, crash_hook=crash_hook
    )
    if stop is not None and stop.is_set():
        await jobs.requeue_on_shutdown(engine.pool, job)
        return

    if not await ensure_vectors(
        engine, job, info, total_passages, embed_fn=embed_fn, stop=stop, crash_hook=crash_hook
    ):
        await jobs.requeue_on_shutdown(engine.pool, job)
        return

    target = VersionTarget(
        library_id=info.library_id,
        document_id=info.document_id,
        version_id=info.version_id,
        access=info.access,
        passage_count=total_passages,
    )
    if not await ensure_indexed(
        engine, writer, job, target, total_passages, stop=stop, crash_hook=crash_hook
    ):
        await jobs.requeue_on_shutdown(engine.pool, job)
        return

    await publish_version(engine, writer, job, info, target, crash_hook=crash_hook)


async def _end_exhausted_import(
    engine: Engine, job: ClaimedJob, version_id: UUID, stop: asyncio.Event | None
) -> None:
    """End an import that used up its attempts: as deleted if its document is, else as failed."""
    try:
        deleted = await is_document_deleted(engine, job.document_id)
    except Exception as exc:
        if not is_db_outage(exc):
            raise
        await record_db_outage(engine, job, stop)
        return
    if deleted:
        await _cleanup_deleted_import(engine, job, version_id, stop)
        return
    await fail_version_and_job(
        engine,
        job,
        version_id,
        "too_many_attempts",
        "The import stopped unexpectedly too many times.",
        stop,
    )


async def run_import(
    engine: Engine,
    job: ClaimedJob,
    *,
    embed_fn: EmbedFn = embed_texts,
    stop: asyncio.Event | None = None,
    crash_hook: CrashHook | None = None,
    read_timeout: float = SANDBOX_TIMEOUT_SECONDS,
    lease: timedelta = IMPORT_LEASE,
) -> None:
    assert job.version_id is not None
    assert engine.writer is not None
    version_id = job.version_id

    if (job.attempts - job.outage_waits) > MAX_UNEXPECTED_ATTEMPTS:
        await _end_exhausted_import(engine, job, version_id, stop)
        return

    async with renew_lease(engine.pool, job, lease) as lease_state:
        try:
            await _execute_import(
                engine,
                engine.writer,
                job,
                embed_fn=embed_fn,
                stop=stop,
                crash_hook=crash_hook,
                read_timeout=read_timeout,
            )
        except DocumentDeleted:
            await _cleanup_deleted_import(engine, job, version_id, stop)
        except Exception as exc:
            await handle_import_error(
                engine,
                job,
                version_id,
                exc,
                stop,
                outage_seen=lease_state.outage_seen,
                on_deleted=lambda: _cleanup_deleted_import(engine, job, version_id, stop),
            )
