"""Stored answers and searches. A database trigger removes them when their library changes."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

import asyncpg

Kind = Literal["answer", "search"]


@dataclass(frozen=True)
class Entry:
    key: bytes
    context_key: bytes
    kind: Kind
    question: str
    vector: list[float] | None
    payload: dict[str, Any]


@dataclass(frozen=True)
class Neighbour:
    key: bytes
    question: str
    vector: list[float]


@dataclass(frozen=True)
class CacheUsage:
    kind: str
    entries: int
    hits: int


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


async def revision(pool: asyncpg.Pool, library_id: UUID) -> int | None:
    """A number that grows whenever the searchable content of the library changes."""
    value = await pool.fetchval("SELECT revision FROM libraries WHERE id = $1", library_id)
    return None if value is None else int(value)


async def take(pool: asyncpg.Pool, library_id: UUID, key: bytes) -> dict[str, Any] | None:
    raw = await pool.fetchval(
        """
        UPDATE response_cache SET hits = hits + 1
        WHERE library_id = $1 AND key = $2 AND expires_at > now()
        RETURNING payload
        """,
        library_id,
        key,
    )
    return None if raw is None else dict(json.loads(raw))


async def neighbours(
    pool: asyncpg.Pool, library_id: UUID, context_key: bytes, limit: int
) -> list[Neighbour]:
    rows = await pool.fetch(
        """
        SELECT key, question, vector
        FROM response_cache
        WHERE library_id = $1 AND context_key = $2 AND vector IS NOT NULL AND expires_at > now()
        ORDER BY created_at DESC
        LIMIT $3
        """,
        library_id,
        context_key,
        limit,
    )
    return [
        Neighbour(bytes(row["key"]), row["question"], _unpack(bytes(row["vector"]))) for row in rows
    ]


async def save(
    pool: asyncpg.Pool,
    library_id: UUID,
    entry: Entry,
    *,
    seen_revision: int,
    ttl_seconds: int,
    max_entries: int,
) -> bool:
    """Keep the entry, unless the library changed since the work for it began."""
    async with pool.acquire() as conn, conn.transaction():
        # The lock makes a concurrent change wait, and its trigger then removes this entry too.
        current = await conn.fetchval(
            "SELECT revision FROM libraries WHERE id = $1 FOR SHARE", library_id
        )
        if current != seen_revision:
            return False
        await conn.execute(
            """
            INSERT INTO response_cache
                (library_id, key, context_key, kind, question, vector, payload, expires_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, now() + make_interval(secs => $8))
            ON CONFLICT (library_id, key) DO UPDATE
            SET payload = EXCLUDED.payload, vector = EXCLUDED.vector,
                created_at = now(), expires_at = EXCLUDED.expires_at
            """,
            library_id,
            entry.key,
            entry.context_key,
            entry.kind,
            entry.question,
            None if entry.vector is None else _pack(entry.vector),
            json.dumps(entry.payload),
            float(ttl_seconds),
        )
        await conn.execute(
            """
            DELETE FROM response_cache
            WHERE library_id = $1 AND key IN (
                SELECT key FROM response_cache
                WHERE library_id = $1
                ORDER BY created_at DESC
                OFFSET $2
            )
            """,
            library_id,
            max_entries,
        )
    return True


async def delete_expired(pool: asyncpg.Pool) -> None:
    await pool.execute("DELETE FROM response_cache WHERE expires_at <= now()")


async def clear(pool: asyncpg.Pool, library_id: UUID) -> int:
    rows = await pool.fetch(
        "DELETE FROM response_cache WHERE library_id = $1 RETURNING 1", library_id
    )
    return len(rows)


async def usage(pool: asyncpg.Pool, library_id: UUID) -> list[CacheUsage]:
    rows = await pool.fetch(
        """
        SELECT kind, count(*) AS entries, sum(hits) AS hits
        FROM response_cache
        WHERE library_id = $1 AND expires_at > now()
        GROUP BY kind ORDER BY kind
        """,
        library_id,
    )
    return [CacheUsage(row["kind"], int(row["entries"]), int(row["hits"])) for row in rows]
