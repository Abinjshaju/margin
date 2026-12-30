"""Postgres-backed job queue with lease renewal and fencing claims."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

Conn = asyncpg.Pool | asyncpg.Connection | PoolConnectionProxy


class LostClaim(Exception):
    """Raised when a worker's lease or claim is no longer current."""


@dataclass(frozen=True)
class ClaimedJob:
    id: UUID
    library_id: UUID
    kind: str
    document_id: UUID | None
    version_id: UUID | None
    attempts: int
    outage_waits: int
    claim: int
    phase: str | None
    done: int
    total: int


def retry_delay(attempts: int) -> timedelta:
    """Return 5 s doubling to 5 minutes, with +/- 20% jitter."""
    exponent = min(max(0, attempts - 1), 6)
    base_seconds = min(300.0, 5.0 * (2**exponent))
    return timedelta(seconds=base_seconds * random.uniform(0.8, 1.2))


async def claim(pool: asyncpg.Pool, lease: timedelta) -> ClaimedJob | None:
    async with pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            """
            WITH candidate AS (
                SELECT id
                FROM jobs
                WHERE (state = 'queued' AND run_after <= clock_timestamp())
                   OR (state = 'processing' AND lease_until <= clock_timestamp())
                ORDER BY (kind = 'delete') DESC, created_at ASC, id ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE jobs j
            SET state = 'processing',
                attempts = j.attempts + 1,
                claim = j.claim + 1,
                lease_until = clock_timestamp() + $1::interval
            FROM candidate c
            WHERE j.id = c.id
            RETURNING
                j.id, j.library_id, j.kind, j.document_id, j.version_id,
                j.attempts, j.outage_waits, j.claim, j.phase, j.done, j.total
            """,
            lease,
        )
    if row is None:
        return None
    return ClaimedJob(
        id=row["id"],
        library_id=row["library_id"],
        kind=row["kind"],
        document_id=row["document_id"],
        version_id=row["version_id"],
        attempts=int(row["attempts"]),
        outage_waits=int(row["outage_waits"]),
        claim=int(row["claim"]),
        phase=row["phase"],
        done=int(row["done"]),
        total=int(row["total"]),
    )


async def renew(pool: asyncpg.Pool, job: ClaimedJob, lease: timedelta) -> bool:
    row = await pool.fetchrow(
        """
        UPDATE jobs
        SET lease_until = clock_timestamp() + $3::interval
        WHERE id = $1
          AND claim = $2
          AND state = 'processing'
          AND lease_until > clock_timestamp()
        RETURNING id
        """,
        job.id,
        job.claim,
        lease,
    )
    return row is not None


async def require_claim(conn: asyncpg.Connection | PoolConnectionProxy, job: ClaimedJob) -> None:
    row = await conn.fetchrow(
        """
        SELECT claim, state, (lease_until > clock_timestamp()) AS lease_valid
        FROM jobs
        WHERE id = $1
        FOR UPDATE
        """,
        job.id,
    )
    if (
        row is None
        or int(row["claim"]) != job.claim
        or row["state"] != "processing"
        or not row["lease_valid"]
    ):
        raise LostClaim(f"Claim {job.claim} for job {job.id} is no longer current")


async def retry_later(
    conn: Conn,
    job: ClaimedJob,
    code: str,
    reason: str,
    *,
    count_outage: bool = False,
    require_lease: bool = True,
) -> bool:
    step = (job.outage_waits + 1) if count_outage else max(1, job.attempts - job.outage_waits)
    delay = retry_delay(step)
    row = await conn.fetchrow(
        """
        UPDATE jobs
        SET state = 'queued',
            lease_until = NULL,
            run_after = clock_timestamp() + $5::interval,
            reason_code = $3,
            reason = $4,
            outage_waits = outage_waits + CASE WHEN $6 THEN 1 ELSE 0 END
        WHERE id = $1
          AND claim = $2
          AND state = 'processing'
          AND (NOT $7 OR lease_until > clock_timestamp())
        RETURNING id
        """,
        job.id,
        job.claim,
        code,
        reason,
        delay,
        count_outage,
        require_lease,
    )
    return row is not None


async def requeue_on_shutdown(conn: Conn, job: ClaimedJob) -> bool:
    row = await conn.fetchrow(
        """
        UPDATE jobs
        SET state = 'queued',
            lease_until = NULL,
            run_after = clock_timestamp(),
            attempts = GREATEST(0, attempts - 1)
        WHERE id = $1
          AND claim = $2
          AND state = 'processing'
          AND lease_until > clock_timestamp()
        RETURNING id
        """,
        job.id,
        job.claim,
    )
    return row is not None


async def fail(conn: Conn, job: ClaimedJob, code: str, reason: str) -> bool:
    row = await conn.fetchrow(
        """
        UPDATE jobs
        SET state = 'failed',
            lease_until = NULL,
            finished_at = clock_timestamp(),
            reason_code = $3,
            reason = $4
        WHERE id = $1
          AND claim = $2
          AND state = 'processing'
          AND lease_until > clock_timestamp()
        RETURNING id
        """,
        job.id,
        job.claim,
        code,
        reason,
    )
    return row is not None


async def finish(conn: Conn, job: ClaimedJob) -> bool:
    row = await conn.fetchrow(
        """
        UPDATE jobs
        SET state = 'ready',
            lease_until = NULL,
            finished_at = clock_timestamp(),
            reason_code = NULL,
            reason = NULL
        WHERE id = $1
          AND claim = $2
          AND state = 'processing'
          AND lease_until > clock_timestamp()
        RETURNING id
        """,
        job.id,
        job.claim,
    )
    return row is not None
