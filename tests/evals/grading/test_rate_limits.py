import asyncio
from unittest.mock import AsyncMock

import pytest

from evals.grading.rate_limits import RateLimiter, RateLimitStop, RequestTooLargeError
from tests.evals.grading.judge_helpers import FakeClock


def test_rate_limiter_enforces_rpm_and_tpm_waits() -> None:
    clock = FakeClock(start=100.0)

    # RPM=2 triggers 60s wait on 3rd request.
    rpm_limiter = RateLimiter(rpm=2, tpm=10_000, tpd=100_000, clock=clock, sleep=clock.sleep)
    asyncio.run(rpm_limiter.before_request(10, 5))
    rpm_limiter.record(10)
    asyncio.run(rpm_limiter.before_request(10, 4))
    rpm_limiter.record(10)
    asyncio.run(rpm_limiter.before_request(10, 3))
    assert clock.slept == [60.0]

    # TPM=100 triggers wait when 60 + 50 > 100.
    clock.slept.clear()
    tpm_limiter = RateLimiter(rpm=10, tpm=100, tpd=100_000, clock=clock, sleep=clock.sleep)
    asyncio.run(tpm_limiter.before_request(60, 5))
    tpm_limiter.record(60)
    asyncio.run(tpm_limiter.before_request(50, 4))
    assert clock.slept == [60.0]


def test_rate_limiter_rejects_single_request_over_tpm() -> None:
    limiter = RateLimiter(tpm=100, clock=lambda: 100.0, sleep=AsyncMock())
    with pytest.raises(RequestTooLargeError, match="TPM"):
        asyncio.run(limiter.before_request(101, 5))


def test_rate_limiter_enforces_both_daily_limits_and_day_rollover() -> None:
    now = 1_700_000_000.0
    rpd_limiter = RateLimiter(rpd=1, tpd=1000, clock=lambda: now, sleep=AsyncMock())
    rpd_limiter.record(10)
    with pytest.raises(RateLimitStop, match="Daily rate limit"):
        asyncio.run(rpd_limiter.before_request(10, 4))

    tpd_limiter = RateLimiter(rpd=100, tpd=100, clock=lambda: now, sleep=AsyncMock())
    tpd_limiter.record(80)
    with pytest.raises(RateLimitStop, match="Daily rate limit"):
        asyncio.run(tpd_limiter.before_request(30, 4))

    # Next UTC day resets counters.
    now += 86_400.0
    asyncio.run(tpd_limiter.before_request(30, 4))
    assert tpd_limiter.day_requests == 0 and tpd_limiter.day_tokens == 0


def test_rate_limiter_429_short_long_and_missing_retry_after() -> None:
    slept: list[float] = []

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)

    limiter = RateLimiter(clock=lambda: 100.0, sleep=fake_sleep)
    asyncio.run(limiter.handle_429("5", remaining=3))
    asyncio.run(limiter.handle_429(None, remaining=2))
    assert slept == [5.0, 10.0]

    with pytest.raises(RateLimitStop, match="2 minutes"):
        asyncio.run(limiter.handle_429("120", remaining=2))


def test_restore_from_rows_counts_only_current_day_request_rows() -> None:
    now = 1_700_000_000.0
    today = int(now // 86_400)
    limiter = RateLimiter(clock=lambda: now, sleep=AsyncMock())
    limiter.restore_from_rows(
        [
            {"kind": "grade", "utc_day": today, "attempts": 5, "prompt_tokens": 999},
            {"kind": "request", "utc_day": today - 1, "tokens": 500},
            {"kind": "request", "utc_day": today, "tokens": 120},
            {"kind": "request", "utc_day": today, "tokens": 0},
        ]
    )
    assert limiter.day_requests == 2
    assert limiter.day_tokens == 120
