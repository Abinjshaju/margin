"""What can go wrong when talking to Margin."""

from __future__ import annotations


class MarginError(Exception):
    """Every error this package raises on purpose."""


class MarginUnreachable(MarginError):
    """No answer arrived: wrong address, Margin is off, or the connection broke."""


class ApiError(MarginError):
    """Margin refused or failed. `request_id` finds the request in Margin's log."""

    def __init__(
        self, message: str, *, status: int, code: str | None = None, request_id: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id


class ImportFailed(MarginError):
    """Margin could not read the file. Sending it again unchanged will not help."""


class ImportTimeout(MarginError):
    """The import has not finished yet. It goes on in Margin, and waiting again is fine."""
