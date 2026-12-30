"""Error classification, outage backoff, and failure recording for import jobs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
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


async def record_db_outage(engine: Engine, job: ClaimedJob, stop: asyncio.Event | None) -> None:
    """Retry saving a DB outage until it succeeds, claim is lost, or stop is set."""
    backoff = 1.0
    while stop is None or not stop.is_set():
        try:
            await jobs.retry_later(
                engine.pool,
                job,
                "database_outage",
                "Database connection lost during import",
                count_outage=True,
            )
            return
        except Exception as exc:
            if not is_db_outage(exc):
                raise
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
    engine: Engine, job: ClaimedJob, version_id: UUID, stop: asyncio.Event | None
) -> None:
    logger.exception("Unexpected error during import job %s", job.id)
    if (job.attempts - job.outage_waits) >= MAX_UNEXPECTED_ATTEMPTS:
        await fail_version_and_job(
            engine,
            job,
            version_id,
            "unexpected_error",
            "Unexpected error while importing",
            stop,
        )
        return
    try:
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


async def handle_import_error(
    engine: Engine,
    job: ClaimedJob,
    version_id: UUID,
    exc: Exception,
    stop: asyncio.Event | None,
) -> None:
    """Route import or deleted-import cleanup errors consistently."""
    if isinstance(exc, LostClaim):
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
        await fail_version_and_job(engine, job, version_id, exc.code, exc.reason, stop)
    elif isinstance(exc, ServiceUnavailable):
        await record_service_unavailable(engine, job, exc, stop)
    elif is_db_outage(exc):
        logger.warning("Database outage during import job %s; recording outage", job.id)
        await record_db_outage(engine, job, stop)
    else:
        await handle_unexpected_error(engine, job, version_id, stop)
