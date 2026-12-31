"""Background worker CLI command using open_engine with startup retry."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
from urllib.parse import urlparse

from margin.settings import Settings
from margin.startup import StartupError, open_engine
from margin.worker.loop import MAX_ERROR_BACKOFF_SECONDS, run_worker

logger = logging.getLogger(__name__)


def redact_secret(message: str, database_url: str) -> str:
    if database_url:
        password = urlparse(database_url).password
        if password:
            message = message.replace(password, "***")
    return " ".join(message.splitlines())


async def run_worker_cli(settings: Settings) -> int:
    if not settings.database_url:
        print("MARGIN_DATABASE_URL is required", file=sys.stderr)
        return 1

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    backoff = 1.0
    while not stop.is_set():
        try:
            async with open_engine(settings) as engine:
                await run_worker(engine, stop)
                return 0
        except StartupError as exc:
            if not exc.temporary:
                detail = redact_secret(exc.message, settings.database_url)
                print(f"Error: {detail}", file=sys.stderr)
                return 1
            logger.warning("Worker startup failed: %s; retrying in %.1fs", exc.message, backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            backoff = min(MAX_ERROR_BACKOFF_SECONDS, backoff * 2.0)
    return 0
