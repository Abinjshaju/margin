"""Bound how many model-heavy requests one process runs at once."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from margin.errors import Overloaded

SLOT_WAIT_SECONDS = 10.0


class Slots:
    def __init__(self, count: int, wait_seconds: float = SLOT_WAIT_SECONDS) -> None:
        self._semaphore = asyncio.Semaphore(count)
        self._wait_seconds = wait_seconds

    async def acquire(self) -> None:
        try:
            await asyncio.wait_for(self._semaphore.acquire(), self._wait_seconds)
        except TimeoutError as exc:
            raise Overloaded("Too many requests are running; retry later") from exc

    def release(self) -> None:
        self._semaphore.release()

    @asynccontextmanager
    async def hold(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()
