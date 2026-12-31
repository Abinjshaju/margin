"""Idempotency key lookup and persistence."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.errors import Conflict


@dataclass(frozen=True)
class IdempotencyHit:
    document_id: UUID
    version_id: UUID
    job_id: UUID


async def lookup(
    conn: asyncpg.Connection | PoolConnectionProxy | asyncpg.Pool,
    library_id: UUID,
    key: str,
    request_sha256: bytes,
) -> IdempotencyHit | None:
    row = await conn.fetchrow(
        """
        SELECT
            k.request_sha256,
            k.document_id,
            k.job_id,
            (k.created_at > clock_timestamp() - interval '24 hours') AS valid,
            j.version_id
        FROM idempotency_keys k
        JOIN jobs j ON j.id = k.job_id
        JOIN documents d ON d.id = k.document_id
        WHERE k.library_id = $1 AND k.key = $2 AND d.deleted_at IS NULL
        """,
        library_id,
        key,
    )
    if row is None or not row["valid"]:
        return None
    if bytes(row["request_sha256"]) != request_sha256:
        raise Conflict("Idempotency-Key was already used with different request content")
    return IdempotencyHit(
        document_id=row["document_id"],
        version_id=row["version_id"],
        job_id=row["job_id"],
    )


async def save(
    conn: asyncpg.Connection | PoolConnectionProxy,
    library_id: UUID,
    key: str | None,
    request_sha256: bytes,
    document_id: UUID,
    job_id: UUID,
) -> None:
    if key is None:
        return
    await conn.execute(
        """
        INSERT INTO idempotency_keys (library_id, key, request_sha256, document_id, job_id)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (library_id, key) DO UPDATE
        SET request_sha256 = EXCLUDED.request_sha256,
            document_id = EXCLUDED.document_id,
            job_id = EXCLUDED.job_id,
            created_at = clock_timestamp()
        """,
        library_id,
        key,
        request_sha256,
        document_id,
        job_id,
    )
