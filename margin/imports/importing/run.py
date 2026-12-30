"""Top-level import job orchestration, lease renewal, and error handling."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import timedelta
from uuid import UUID

import asyncpg

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.imports.importing.common import (
    IMPORT_LEASE,
    CrashHook,
    DocumentDeleted,
    EmbedFn,
    PermanentImportError,
    VersionInfo,
)
from margin.imports.importing.embedding import ensure_vectors
from margin.imports.importing.indexing import ensure_indexed
from margin.imports.importing.publishing import publish_version
from margin.imports.importing.reading import ensure_passages
from margin.reading.sandbox import SANDBOX_TIMEOUT_SECONDS, SandboxStopped
from margin.services.providers import embed_texts
from margin.services.search.qdrant_index import IndexWriter, VersionTarget
from margin.storage import jobs
from margin.storage.jobs import ClaimedJob, LostClaim

logger = logging.getLogger(__name__)

LEASE_RENEW_INTERVAL = 15.0
MAX_UNEXPECTED_ATTEMPTS = 5


async def _renew_loop(pool: asyncpg.Pool, job: ClaimedJob, lease: timedelta) -> None:
    while True:
        await asyncio.sleep(LEASE_RENEW_INTERVAL)
        try:
            if not await jobs.renew(pool, job, lease):
                return
        except (asyncpg.PostgresError, OSError, TimeoutError):
            logger.warning("Lease renewal failed for job %s; will retry", job.id, exc_info=True)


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


async def _fail_version_and_job(
    pool: asyncpg.Pool, job: ClaimedJob, version_id: UUID, code: str, reason: str
) -> None:
    try:
        async with pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await conn.execute("UPDATE versions SET state = 'failed' WHERE id = $1", version_id)
            await jobs.fail(conn, job, code, reason)
    except LostClaim:
        logger.info("Lost claim while failing import job %s", job.id)


async def _cleanup_deleted_import(engine: Engine, job: ClaimedJob, version_id: UUID) -> None:
    try:
        if engine.writer is not None:
            with contextlib.suppress(ServiceUnavailable):
                async with engine.pool.acquire() as conn, conn.transaction():
                    await jobs.require_claim(conn, job)
                    await engine.writer.remove(conn, [version_id])
        await engine.files.delete(job.library_id, version_id)
        async with engine.pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await jobs.finish(conn, job)
    except LostClaim:
        logger.info("Lost claim while cleaning up deleted import job %s", job.id)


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


async def _handle_unexpected_error(engine: Engine, job: ClaimedJob, version_id: UUID) -> None:
    logger.exception("Unexpected error during import job %s", job.id)
    if (job.attempts - job.outage_waits) >= MAX_UNEXPECTED_ATTEMPTS:
        await _fail_version_and_job(
            engine.pool,
            job,
            version_id,
            "unexpected_error",
            "Unexpected error while importing",
        )
    else:
        await jobs.retry_later(
            engine.pool,
            job,
            "unexpected_error",
            "Unexpected error while importing",
            count_outage=False,
        )


async def _stop_renewer(renewer: asyncio.Task[None], job_id: UUID) -> None:
    renewer.cancel()
    try:
        await renewer
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.warning("Lease renewal task ended with error for job %s", job_id, exc_info=True)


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

    if (job.attempts - job.outage_waits) > MAX_UNEXPECTED_ATTEMPTS:
        await _fail_version_and_job(
            engine.pool,
            job,
            job.version_id,
            "too_many_attempts",
            "The import stopped unexpectedly too many times.",
        )
        return

    renewer = asyncio.create_task(_renew_loop(engine.pool, job, lease))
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
    except LostClaim:
        logger.info("Lost claim on import job %s", job.id)
    except SandboxStopped:
        await jobs.requeue_on_shutdown(engine.pool, job)
    except DocumentDeleted:
        await _cleanup_deleted_import(engine, job, job.version_id)
    except PermanentImportError as exc:
        await _fail_version_and_job(engine.pool, job, job.version_id, exc.code, exc.reason)
    except ServiceUnavailable as exc:
        await jobs.retry_later(
            engine.pool, job, "service_unavailable", exc.message, count_outage=True
        )
    except (asyncpg.PostgresConnectionError, asyncpg.InterfaceError):
        logger.warning("Database connection lost during import job %s; leaving to lease", job.id)
    except Exception:
        await _handle_unexpected_error(engine, job, job.version_id)
    finally:
        await _stop_renewer(renewer, job.id)
