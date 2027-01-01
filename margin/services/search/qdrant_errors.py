"""Translate Qdrant outages and 429/5xx responses into ServiceUnavailable."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TypeVar

from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from margin.errors import ServiceUnavailable

T = TypeVar("T")

_OUTAGE_STATUS_CODES = frozenset({401, 403, 404, 429})


@asynccontextmanager
async def qdrant_call() -> AsyncIterator[None]:
    """Map Qdrant outages, rate limits, auth/collection errors, and 5xx to ServiceUnavailable."""
    try:
        yield
    except ResourceExhaustedResponse as exc:
        raise ServiceUnavailable("Search index is unavailable") from exc
    except UnexpectedResponse as exc:
        if exc.status_code in _OUTAGE_STATUS_CODES or (
            exc.status_code is not None and exc.status_code >= 500
        ):
            raise ServiceUnavailable("Search index is unavailable") from exc
        raise
    except (ResponseHandlingException, OSError, TimeoutError) as exc:
        raise ServiceUnavailable("Search index is unavailable") from exc


READ_RETRY_SECONDS = 0.2


async def qdrant_read(call: Callable[[], Awaitable[T]]) -> T:
    """Try a read once more after a short, varied pause: a restart or dropped connection passes."""
    try:
        async with qdrant_call():
            return await call()
    except ServiceUnavailable:
        await asyncio.sleep(READ_RETRY_SECONDS * random.uniform(0.5, 1.5))
    async with qdrant_call():
        return await call()
