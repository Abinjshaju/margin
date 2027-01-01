"""Stop calling something that keeps failing, and try it again after a pause."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic

FAILURES_TO_OPEN = 3
COOLDOWN_SECONDS = 30.0


class CircuitBreaker:
    """Opens after several failures in a row, then lets one call through per cooldown.

    Without it, every request during an outage waits for its own timeouts and retries while
    holding one of the few answer slots.
    """

    def __init__(
        self,
        failures_to_open: int = FAILURES_TO_OPEN,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._failures_to_open = failures_to_open
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._next_trial = 0.0

    @property
    def is_open(self) -> bool:
        """Whether a call now would be refused; unlike allows_call, it uses up no trial."""
        return self._failures >= self._failures_to_open and self._clock() < self._next_trial

    def allows_call(self) -> bool:
        if self._failures < self._failures_to_open:
            return True
        if self.is_open:
            return False
        # This caller is the trial. Others wait out another cooldown, also if it is cancelled.
        self._next_trial = self._clock() + self._cooldown_seconds
        return True

    def record_success(self) -> None:
        self._failures = 0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._failures_to_open:
            self._next_trial = self._clock() + self._cooldown_seconds
