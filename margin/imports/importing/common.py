"""Shared types and locking transactions for import phases."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.engine import Engine
from margin.reading.formats import MediaType
from margin.storage import jobs
from margin.storage.jobs import ClaimedJob
from margin.storage.locks import lock_document_for_share
from margin.storage.passages import DocumentDeleted

IMPORT_LEASE = timedelta(seconds=60)

EmbedFn = Callable[[list[str], Literal["document", "query"]], Awaitable[list[list[float]]]]
CrashHook = Callable[[str], None]
Conn = asyncpg.Connection | PoolConnectionProxy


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
