"""Storage capacity and cached usage accounting."""

from __future__ import annotations

import shutil
from pathlib import Path
from time import monotonic

import asyncpg
from asyncpg.pool import PoolConnectionProxy

BYTES_PER_PASSAGE = 8192
CACHE_TTL_SECONDS = 30.0


async def used_bytes(conn: asyncpg.Pool | asyncpg.Connection | PoolConnectionProxy) -> int:
    value = await conn.fetchval(
        """
        SELECT
            pg_database_size(current_database())::bigint
            + COALESCE(SUM(size_bytes + passage_count::bigint * $1), 0)
        FROM versions
        """,
        BYTES_PER_PASSAGE,
    )
    return int(value or 0)


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


class UsageMeter:
    """Per-Engine cached disk-usage meter refreshed at most every 30 seconds."""

    def __init__(self, ttl_seconds: float = CACHE_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._cached_at: float | None = None
        self._base_bytes: int = 0
        self._added_bytes: int = 0

    async def current_used(
        self, conn: asyncpg.Pool | asyncpg.Connection | PoolConnectionProxy
    ) -> int:
        now = monotonic()
        if self._cached_at is None or (now - self._cached_at) >= self._ttl_seconds:
            self._base_bytes = await used_bytes(conn)
            self._added_bytes = 0
            self._cached_at = now
        return self._base_bytes + self._added_bytes

    def record_upload(self, size_bytes: int) -> None:
        if self._cached_at is not None:
            self._added_bytes += size_bytes
