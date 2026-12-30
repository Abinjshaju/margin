"""Liveness and readiness; neither needs a key."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable

from fastapi import APIRouter, Request

from margin.api.auth import get_engine
from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.storage import database

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

CHECK_TIMEOUT_SECONDS = 3.0


async def _alias_exists(engine: Engine) -> bool:
    assert engine.qdrant is not None
    response = await engine.qdrant.get_aliases()
    return any(alias.alias_name == engine.alias_name for alias in response.aliases)


async def _require(part: str, check: Awaitable[bool]) -> None:
    try:
        passed = await asyncio.wait_for(check, CHECK_TIMEOUT_SECONDS)
    # Any failure of a dependency means "not ready"; its address stays out of the reply.
    except Exception as exc:
        logger.warning("Readiness check for %s failed: %s", part, type(exc).__name__)
        passed = False
    if not passed:
        raise ServiceUnavailable(f"Not ready: {part}", code="not_ready")


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> dict[str, str]:
    engine = get_engine(request)
    await _require("postgres", database.is_current(engine.pool))
    await _require("qdrant", _alias_exists(engine))
    return {"status": "ready"}
