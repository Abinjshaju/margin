"""Error classification, outage backoff, and failure recording for import jobs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from uuid import UUID

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.imports.importing.common import PermanentImportError
from margin.reading.sandbox import SandboxStopped
from margin.storage import jobs
from margin.storage.database import is_db_outage
from margin.storage.jobs import ClaimedJob, LostClaim

logger = logging.getLogger(__name__)

MAX_UNEXPECTED_ATTEMPTS = 5
MAX_OUTAGE_BACKOFF_SECONDS = 30.0


async def is_document_deleted(engine: Engine, document_id: UUID | None) -> bool:
    if document_id is None:
        return False
    row = await engine.pool.fetchrow("SELECT deleted_at FROM documents WHERE id = $1", document_id)
    return row is None or row["deleted_at"] is not None


async def record_db_outage(engine: Engine, job: ClaimedJob, stop: asyncio.Event | None) -> None:
    """Retry saving a DB outage fenced on claim (ignoring lease expiry) until saved or stopped."""
    backoff = 1.0
    while True:
        try:
            saved = await jobs.retry_later(
                engine.pool,
                job,
                "database_outage",
                "Database connection lost during import",
                count_outage=True,
                require_lease=False,
            )
            if not saved:
                logger.info(
                    "Did not record DB outage for job %s (claim %s already superseded)",
                    job.id,
                    job.claim,
                )
            return
        except Exception as exc:
            if not is_db_outage(exc):
                raise
            if stop is not None and stop.is_set():
                return
            logger.warning(
                "Database unavailable while recording outage for job %s; retrying in %.1fs",
                job.id,
                backoff,
            )
            if stop is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=backoff)
            else:
                await asyncio.sleep(backoff)
            backoff = min(MAX_OUTAGE_BACKOFF_SECONDS, backoff * 2.0)


async def record_service_unavailable(
    engine: Engine, job: ClaimedJob, exc: ServiceUnavailable, stop: asyncio.Event | None
) -> None:
    try:
        await jobs.retry_later(
            engine.pool, job, "service_unavailable", exc.message, count_outage=True
        )
    except Exception as db_exc:
        if is_db_outage(db_exc):
            await record_db_outage(engine, job, stop)
        else:
            raise


async def fail_version_and_job(
    engine: Engine,
    job: ClaimedJob,
    version_id: UUID,
    code: str,
    reason: str,
    stop: asyncio.Event | None,
) -> None:
    try:
        async with engine.pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await conn.execute("UPDATE versions SET state = 'failed' WHERE id = $1", version_id)
            await jobs.fail(conn, job, code, reason)
    except LostClaim:
        logger.info("Lost claim while failing import job %s", job.id)
    except Exception as exc:
        if is_db_outage(exc):
            await record_db_outage(engine, job, stop)
        else:
            raise


async def handle_unexpected_error(
    engine: Engine,
    job: ClaimedJob,
    version_id: UUID,
    stop: asyncio.Event | None,
    *,
    on_deleted: Callable[[], Awaitable[None]] | None = None,
) -> None:
    logger.exception("Unexpected error during import job %s", job.id)
    try:
        deleted = await is_document_deleted(engine, job.document_id)
        if deleted and on_deleted is not None:
            await on_deleted()
            return
        # A deleted document's job ends as deleted, so a failing clean-up is retried for ever.
        if not deleted and (job.attempts - job.outage_waits) >= MAX_UNEXPECTED_ATTEMPTS:
            await fail_version_and_job(
                engine,
                job,
                version_id,
                "unexpected_error",
                "Unexpected error while importing",
                stop,
            )
            return
        await jobs.retry_later(
            engine.pool,
            job,
            "unexpected_error",
            "Unexpected error while importing",
            count_outage=False,
        )
    except Exception as exc:
        if is_db_outage(exc):
            await record_db_outage(engine, job, stop)
        else:
            raise


async def _fail_or_clean_up(
    engine: Engine,
    job: ClaimedJob,
    version_id: UUID,
    error: PermanentImportError,
    stop: asyncio.Event | None,
    on_deleted: Callable[[], Awaitable[None]] | None,
) -> None:
    """A deletion can look like a bad file (the stored file is gone), so check it first."""
    try:
        if on_deleted is not None and await is_document_deleted(engine, job.document_id):
            await on_deleted()
            return
    except Exception as exc:
        if not is_db_outage(exc):
            raise
        await record_db_outage(engine, job, stop)
        return
    await fail_version_and_job(engine, job, version_id, error.code, error.reason, stop)


async def handle_import_error(
    engine: Engine,
    job: ClaimedJob,
    version_id: UUID,
    exc: Exception,
    stop: asyncio.Event | None,
    *,
    outage_seen: bool = False,
    on_deleted: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Route import or deleted-import cleanup errors consistently."""
    if isinstance(exc, LostClaim):
        if outage_seen:
            logger.warning("Lease of job %s ran out in a DB outage; recording it", job.id)
            await record_db_outage(engine, job, stop)
        else:
            logger.info("Lost claim on import job %s", job.id)
    elif isinstance(exc, SandboxStopped):
        try:
            await jobs.requeue_on_shutdown(engine.pool, job)
        except Exception as db_exc:
            if is_db_outage(db_exc):
                await record_db_outage(engine, job, stop)
            else:
                raise
    elif isinstance(exc, PermanentImportError):
        await _fail_or_clean_up(engine, job, version_id, exc, stop, on_deleted)
    elif isinstance(exc, ServiceUnavailable):
        await record_service_unavailable(engine, job, exc, stop)
    elif is_db_outage(exc):
        logger.warning("Database outage during import job %s; recording outage", job.id)
        await record_db_outage(engine, job, stop)
    else:
        await handle_unexpected_error(engine, job, version_id, stop, on_deleted=on_deleted)
