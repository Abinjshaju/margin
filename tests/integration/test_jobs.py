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
        asyncio.wait_for(jobs.claim(db_pool, timedelta(seconds=30)), timeout=5.0),
        asyncio.wait_for(jobs.claim(db_pool, timedelta(seconds=30)), timeout=5.0),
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


def test_retry_delay_bounds_and_cap() -> None:
    d1 = jobs.retry_delay(1)
    d2 = jobs.retry_delay(2)
    d20 = jobs.retry_delay(20)
    d2000 = jobs.retry_delay(2000)

    assert timedelta(seconds=4.0) <= d1 <= timedelta(seconds=6.0)
    assert timedelta(seconds=8.0) <= d2 <= timedelta(seconds=12.0)
    assert timedelta(seconds=240.0) <= d20 <= timedelta(seconds=360.0)
    assert timedelta(seconds=240.0) <= d2000 <= timedelta(seconds=360.0)


@pytest.mark.asyncio
async def test_claim_skips_locked_queued_job(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    job_id = await _enqueue(db_pool, lib_id)

    async with db_pool.acquire() as conn, conn.transaction():
        await conn.fetchrow("SELECT id FROM jobs WHERE id = $1 FOR UPDATE", job_id)
        assert await jobs.claim(db_pool, timedelta(seconds=30)) is None


@pytest.mark.asyncio
async def test_expired_lease_cannot_renew_retry_fail_or_finish_without_reclaim(
    db_pool: asyncpg.Pool,
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    await _enqueue(db_pool, lib_id)
    job = await jobs.claim(db_pool, timedelta(seconds=30))
    assert job is not None

    await db_pool.execute(
        "UPDATE jobs SET lease_until = now() - interval '5 seconds' WHERE id = $1",
        job.id,
    )
    assert await jobs.renew(db_pool, job, timedelta(seconds=30)) is False
    assert await jobs.retry_later(db_pool, job, "err", "reason") is False
    assert await jobs.fail(db_pool, job, "err", "reason") is False
    assert await jobs.finish(db_pool, job) is False


@pytest.mark.asyncio
async def test_retry_later_respects_run_after_and_state_transitions(
    db_pool: asyncpg.Pool,
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    await _enqueue(db_pool, lib_id)
    job1 = await jobs.claim(db_pool, timedelta(seconds=30))
    assert job1 is not None
    assert await jobs.renew(db_pool, job1, timedelta(seconds=60)) is True

    assert await jobs.retry_later(db_pool, job1, "transient", "timeout") is True
    assert await jobs.claim(db_pool, timedelta(seconds=30)) is None

    await db_pool.execute(
        "UPDATE jobs SET run_after = now() - interval '1 second' WHERE id = $1",
        job1.id,
    )
    job2 = await jobs.claim(db_pool, timedelta(seconds=30))
    assert job2 is not None
    assert await jobs.fail(db_pool, job2, "fatal", "bad pdf") is True
    row = await db_pool.fetchrow("SELECT state, reason_code FROM jobs WHERE id = $1", job2.id)
    assert row is not None and row["state"] == "failed" and row["reason_code"] == "fatal"

    await _enqueue(db_pool, lib_id)
    job3 = await jobs.claim(db_pool, timedelta(seconds=30))
    assert job3 is not None
    assert await jobs.finish(db_pool, job3) is True
    done_row = await db_pool.fetchrow("SELECT state FROM jobs WHERE id = $1", job3.id)
    assert done_row is not None and done_row["state"] == "ready"
