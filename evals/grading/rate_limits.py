"""Free-tier rate limits, persistent daily counters, and injectable timing."""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

DEFAULT_RPM = 10
DEFAULT_RPD = 100
DEFAULT_TPM = 8000
DEFAULT_TPD = 200_000
MAX_RETRY_AFTER_SECONDS = 120.0
SECONDS_PER_DAY = 86_400


class RateLimitStop(RuntimeError):
    def __init__(self, message: str, remaining: int) -> None:
        super().__init__(message)
        self.remaining = remaining


class RequestTooLargeError(ValueError):
    pass


class RateLimiter:
    def __init__(
        self,
        *,
        rpm: int = DEFAULT_RPM,
        rpd: int = DEFAULT_RPD,
        tpm: int = DEFAULT_TPM,
        tpd: int = DEFAULT_TPD,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.rpm = rpm
        self.rpd = rpd
        self.tpm = tpm
        self.tpd = tpd
        self.clock = clock
        self.sleep = sleep
        self._window: deque[tuple[float, int]] = deque()
        self._day = self.current_day()
        self.day_requests = 0
        self.day_tokens = 0

    def current_day(self) -> int:
        return int(self.clock() // SECONDS_PER_DAY)

    def restore_from_rows(self, rows: list[dict[str, Any]]) -> None:
        today = self.current_day()
        self._day = today
        self.day_requests = 0
        self.day_tokens = 0
        for row in rows:
            if row.get("kind") == "request" and row.get("utc_day") == today:
                self.day_requests += 1
                self.day_tokens += int(row.get("tokens", 0))

    def _roll_day(self) -> None:
        today = self.current_day()
        if today != self._day:
            self._day = today
            self.day_requests = 0
            self.day_tokens = 0

    def _prune_window(self, now: float) -> None:
        while self._window and now - self._window[0][0] >= 60.0:
            self._window.popleft()

    async def before_request(self, estimated_tokens: int, remaining: int) -> None:
        if estimated_tokens > self.tpm:
            raise RequestTooLargeError(
                f"Estimated request ({estimated_tokens} tokens) exceeds {self.tpm} TPM limit"
            )
        self._roll_day()
        if self.day_requests >= self.rpd or self.day_tokens + estimated_tokens > self.tpd:
            raise RateLimitStop(
                f"Daily rate limit reached; {remaining} grades remaining. "
                "Run the same command to resume.",
                remaining,
            )
        while True:
            now = self.clock()
            self._prune_window(now)
            minute_tokens = sum(tok for _, tok in self._window)
            over_rpm = len(self._window) >= self.rpm
            over_tpm = bool(self._window) and minute_tokens + estimated_tokens > self.tpm
            if not over_rpm and not over_tpm:
                return
            wait = max(0.0, 60.0 - (now - self._window[0][0]))
            await self.sleep(wait)

    def record(self, tokens: int) -> None:
        self._roll_day()
        self.day_requests += 1
        self.day_tokens += tokens
        self._window.append((self.clock(), tokens))

    async def handle_429(self, retry_after: str | None, remaining: int) -> None:
        try:
            wait = float(retry_after) if retry_after is not None else 10.0
        except ValueError:
            wait = 10.0
        if wait >= MAX_RETRY_AFTER_SECONDS:
            raise RateLimitStop(
                f"Rate-limit wait ({wait:.0f}s) exceeds 2 minutes; {remaining} grades remaining. "
                "Run the same command to resume.",
                remaining,
            )
        await self.sleep(max(0.0, wait))
