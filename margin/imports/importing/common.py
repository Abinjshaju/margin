"""Shared types, locking transactions, and passage/vector queries for import phases."""

from __future__ import annotations

import struct
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.engine import Engine
from margin.reading.formats import MediaType
from margin.services.search.collections import DEFAULT_VECTOR_SIZE
from margin.storage import jobs
from margin.storage.jobs import ClaimedJob
from margin.storage.locks import lock_document_for_share

IMPORT_LEASE = timedelta(seconds=60)

EmbedFn = Callable[[list[str], Literal["document", "query"]], Awaitable[list[list[float]]]]
CrashHook = Callable[[str], None]
Conn = asyncpg.Connection | PoolConnectionProxy


class DocumentDeleted(Exception):
    pass


class StorageIOError(Exception):
    """Wraps local file-I/O OSError so it is not misclassified as a database outage."""


class PermanentImportError(Exception):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass(frozen=True)
class VersionInfo:
    version_id: UUID
    document_id: UUID
    library_id: UUID
    number: int
    media_type: MediaType
    access: tuple[str, ...]
    passage_count: int


def hit_hook(hook: CrashHook | None, stage: str) -> None:
    if hook is not None:
        hook(stage)


def unpack_vector(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{DEFAULT_VECTOR_SIZE}f", raw))


async def lock_doc_share(conn: Conn, document_id: UUID) -> None:
    if not await lock_document_for_share(conn, document_id):
        raise DocumentDeleted


@asynccontextmanager
async def locked_doc_tx(engine: Engine, job: ClaimedJob, document_id: UUID) -> AsyncIterator[Conn]:
    async with engine.pool.acquire() as conn, conn.transaction():
        await jobs.require_claim(conn, job)
        await lock_doc_share(conn, document_id)
        yield conn


async def set_progress(conn: Conn, job: ClaimedJob, *, phase: str, done: int, total: int) -> None:
    await conn.execute(
        "UPDATE jobs SET phase = $2, done = $3, total = $4 WHERE id = $1",
        job.id,
        phase,
        done,
        total,
    )


async def passages_with_vectors(
    conn: Conn, version_id: UUID, positions: Sequence[int]
) -> tuple[list[int], list[str], list[list[float]]]:
    rows = await conn.fetch(
        """
        SELECT p.position, p.text, pv.vector
        FROM passages p
        JOIN passage_vectors pv
            ON pv.version_id = p.version_id AND pv.position = p.position
        WHERE p.version_id = $1 AND p.position = ANY($2::int[])
        ORDER BY p.position ASC
        """,
        version_id,
        list(positions),
    )
    if len(rows) != len(positions):
        doc_row = await conn.fetchrow(
            "SELECT d.deleted_at FROM versions v "
            "JOIN documents d ON d.id = v.document_id WHERE v.id = $1",
            version_id,
        )
        if doc_row is None or doc_row["deleted_at"] is not None:
            raise DocumentDeleted
        raise RuntimeError(
            f"Missing vector(s) for version {version_id}: "
            f"requested {len(positions)}, found {len(rows)}"
        )
    return (
        [int(r["position"]) for r in rows],
        [str(r["text"]) for r in rows],
        [unpack_vector(bytes(r["vector"])) for r in rows],
    )
