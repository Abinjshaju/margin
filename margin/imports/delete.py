"""Idempotent document deletion job: remove index points, files, then database rows."""

from __future__ import annotations

import logging
from uuid import UUID

import asyncpg

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.storage import jobs
from margin.storage.jobs import ClaimedJob, LostClaim

logger = logging.getLogger(__name__)


async def run_delete(engine: Engine, job: ClaimedJob) -> None:
    assert engine.writer is not None
    if job.document_id is None:
        await jobs.finish(engine.pool, job)
        return

    try:
        async with engine.pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await conn.execute("SELECT id FROM documents WHERE id = $1 FOR UPDATE", job.document_id)
            rows = await conn.fetch(
                "SELECT id FROM versions WHERE document_id = $1",
                job.document_id,
            )
            version_ids: list[UUID] = [row["id"] for row in rows]
            if version_ids:
                await engine.writer.remove(conn, version_ids)

        for version_id in version_ids:
            await engine.files.delete(job.library_id, version_id)

        async with engine.pool.acquire() as conn, conn.transaction():
            await jobs.require_claim(conn, job)
            await conn.execute("DELETE FROM documents WHERE id = $1", job.document_id)
            await jobs.finish(conn, job)
    except LostClaim:
        logger.info("Lost claim on delete job %s", job.id)
    except ServiceUnavailable as exc:
        await jobs.retry_later(
            engine.pool, job, "service_unavailable", exc.message, count_outage=True
        )
    except (asyncpg.PostgresConnectionError, asyncpg.InterfaceError):
        logger.warning("Database connection lost during delete job %s; leaving to lease", job.id)
    except Exception:
        logger.warning("Unexpected error during delete job %s; will retry", job.id, exc_info=True)
        await jobs.retry_later(
            engine.pool,
            job,
            "delete_error",
            "Unexpected error while deleting",
            count_outage=True,
        )
