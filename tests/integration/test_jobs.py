"""Integration tests for Postgres-backed job claiming, leases, and fencing."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

import asyncpg
import pytest

from margin.storage import jobs, libraries


async def _enqueue(
    pool: asyncpg.Pool,
    library_id: UUID,
    *,
    kind: str = "import",
    state: str = "queued",
    lease_offset_seconds: int | None = None,
) -> UUID:
    job_id = uuid4()
    await pool.execute(
        """
        INSERT INTO jobs (id, library_id, kind, state, lease_until)
        VALUES (
            $1, $2, $3, $4,
            CASE WHEN $5::int IS NULL THEN NULL ELSE now() + ($5::int * interval '1 second') END
        )
        """,
        job_id,
        library_id,
        kind,
        state,
        lease_offset_seconds,
    )
    return job_id


@pytest.mark.asyncio
async def test_two_workers_never_claim_the_same_job(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    job_id = await _enqueue(db_pool, lib_id)

    first, second = await asyncio.gather(
        jobs.claim(db_pool, timedelta(seconds=30)),
        jobs.claim(db_pool, timedelta(seconds=30)),
    )
    claimed = [j for j in (first, second) if j is not None]
    assert len(claimed) == 1
    assert claimed[0].id == job_id
    assert claimed[0].claim == 1
    assert claimed[0].attempts == 1


@pytest.mark.asyncio
async def test_expired_lease_is_claimed_again_with_a_higher_claim(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    job_id = await _enqueue(db_pool, lib_id, state="processing", lease_offset_seconds=-10)

    reclaimed = await jobs.claim(db_pool, timedelta(seconds=30))
    assert reclaimed is not None
    assert reclaimed.id == job_id
    assert reclaimed.claim == 1
    assert reclaimed.attempts == 1


@pytest.mark.asyncio
async def test_old_claim_cannot_save_or_finish(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    await _enqueue(db_pool, lib_id)

    old_job = await jobs.claim(db_pool, timedelta(seconds=30))
    assert old_job is not None

    # Simulate lease expiry in DB so another worker claims the job.
    await db_pool.execute(
        "UPDATE jobs SET lease_until = now() - interval '5 seconds' WHERE id = $1",
        old_job.id,
    )
    new_job = await jobs.claim(db_pool, timedelta(seconds=30))
    assert new_job is not None
    assert new_job.claim == old_job.claim + 1

    assert await jobs.renew(db_pool, old_job, timedelta(seconds=30)) is False
    assert await jobs.retry_later(db_pool, old_job, "err", "reason") is False
    assert await jobs.fail(db_pool, old_job, "err", "reason") is False
    assert await jobs.finish(db_pool, old_job) is False

    async with db_pool.acquire() as conn, conn.transaction():
        with pytest.raises(jobs.LostClaim):
            await jobs.require_claim(conn, old_job)
        await jobs.require_claim(conn, new_job)


@pytest.mark.asyncio
async def test_delete_jobs_are_claimed_before_imports(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    import_id = await _enqueue(db_pool, lib_id, kind="import")
    delete_id = await _enqueue(db_pool, lib_id, kind="delete")

    first = await jobs.claim(db_pool, timedelta(seconds=30))
    second = await jobs.claim(db_pool, timedelta(seconds=30))
    assert first is not None and first.id == delete_id
    assert second is not None and second.id == import_id


@pytest.mark.asyncio
async def test_lease_that_ends_inside_a_transaction_is_lost(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    await _enqueue(db_pool, lib_id)

    job = await jobs.claim(db_pool, timedelta(seconds=0.2))
    assert job is not None

    async with db_pool.acquire() as conn, conn.transaction():
        await asyncio.sleep(0.3)
        with pytest.raises(jobs.LostClaim):
            await jobs.require_claim(conn, job)
