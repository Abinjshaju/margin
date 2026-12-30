"""Storage capacity and usage accounting."""

from __future__ import annotations

import shutil
from pathlib import Path

import asyncpg

BYTES_PER_PASSAGE = 8192


async def used_bytes(pool: asyncpg.Pool) -> int:
    value = await pool.fetchval(
        """
        SELECT
            pg_database_size(current_database())::bigint
            + COALESCE((SELECT SUM(size_bytes)::bigint FROM versions), 0)
            + COALESCE((SELECT SUM(passage_count)::bigint * $1 FROM versions), 0)
        """,
        BYTES_PER_PASSAGE,
    )
    return int(value or 0)


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free
