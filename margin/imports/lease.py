"""Shared lease-renewal context manager for long-running import and delete jobs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

import asyncpg

from margin.storage import jobs
from margin.storage.database import is_db_outage
from margin.storage.jobs import ClaimedJob

logger = logging.getLogger(__name__)

LEASE_RENEW_INTERVAL = 15.0


async def _renew_loop(pool: asyncpg.Pool, job: ClaimedJob, lease: timedelta) -> None:
    while True:
        await asyncio.sleep(LEASE_RENEW_INTERVAL)
        try:
            if not await jobs.renew(pool, job, lease):
                return
        except Exception as exc:
            if not is_db_outage(exc) and not isinstance(exc, asyncpg.PostgresError):
                raise
            logger.warning("Lease renewal failed for job %s; will retry", job.id, exc_info=True)


@asynccontextmanager
async def renew_lease(pool: asyncpg.Pool, job: ClaimedJob, lease: timedelta) -> AsyncIterator[None]:
    """Keep a claimed job's lease alive in the background and stop cleanly on exit."""
    task = asyncio.create_task(_renew_loop(pool, job, lease))
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("Lease renewal task ended with error for job %s", job.id, exc_info=True)
