"""Translate Qdrant outages and 429/5xx responses into ServiceUnavailable."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from margin.errors import ServiceUnavailable


@asynccontextmanager
async def qdrant_call() -> AsyncIterator[None]:
    """Map Qdrant connection, timeout, 429, and 5xx errors to ServiceUnavailable."""
    try:
        yield
    except UnexpectedResponse as exc:
        if exc.status_code == 429 or (exc.status_code is not None and exc.status_code >= 500):
            raise ServiceUnavailable("Search index is unavailable") from exc
        raise
    except (ResponseHandlingException, OSError, TimeoutError) as exc:
        raise ServiceUnavailable("Search index is unavailable") from exc
