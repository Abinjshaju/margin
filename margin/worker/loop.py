"""Worker main loop: claim jobs, run import/delete, and sweep periodically."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from time import monotonic

from margin.engine import Engine
from margin.imports.delete import run_delete
from margin.imports.importing import IMPORT_LEASE, CrashHook, EmbedFn, run_import
from margin.imports.sweep import sweep
from margin.services.providers import embed_texts
from margin.storage import jobs

logger = logging.getLogger(__name__)

IDLE_POLL_SECONDS = 1.0
SWEEP_INTERVAL_SECONDS = 30.0
FILE_SWEEP_INTERVAL_SECONDS = 3600.0
MAX_ERROR_BACKOFF_SECONDS = 30.0


async def _wait_for_stop(stop: asyncio.Event, seconds: float) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


async def run_worker(
    engine: Engine,
    stop: asyncio.Event,
    *,
    embed_fn: EmbedFn = embed_texts,
    crash_hook: CrashHook | None = None,
) -> None:
    last_sweep = 0.0
    last_file_sweep = 0.0
    error_backoff = 1.0

    while not stop.is_set():
        try:
            now = monotonic()
            if now - last_sweep >= SWEEP_INTERVAL_SECONDS:
                include_files = (now - last_file_sweep) >= FILE_SWEEP_INTERVAL_SECONDS
                await sweep(engine, include_files=include_files)
                last_sweep = now
                if include_files:
                    last_file_sweep = now

            job = await jobs.claim(engine.pool, IMPORT_LEASE)
            if job is None:
                error_backoff = 1.0
                await _wait_for_stop(stop, IDLE_POLL_SECONDS)
                continue

            if job.kind == "delete":
                await run_delete(engine, job)
            elif job.kind == "import":
                await run_import(engine, job, embed_fn=embed_fn, stop=stop, crash_hook=crash_hook)
            else:
                logger.warning("Unknown job kind %r for job %s", job.kind, job.id)
                await jobs.fail(engine.pool, job, "unknown_kind", f"Unknown job kind: {job.kind}")
            error_backoff = 1.0
        except Exception as exc:
            logger.warning("Worker loop error: %s; retrying in %.1fs", exc, error_backoff)
            await _wait_for_stop(stop, error_backoff)
            error_backoff = min(MAX_ERROR_BACKOFF_SECONDS, error_backoff * 2.0)
