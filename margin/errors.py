"""Domain error hierarchy mapped to HTTP status codes."""

from __future__ import annotations


class MarginError(Exception):
    """Base error with machine-readable code, safe message, and HTTP status."""

    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class _StatusError(MarginError):
    default_code: str = "error"
    default_status: int = 500

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code or self.default_code, message, self.default_status)


class NotFound(_StatusError):
    default_code = "not_found"
    default_status = 404


class Conflict(_StatusError):
    default_code = "conflict"
    default_status = 409


class InvalidRequest(_StatusError):
    default_code = "invalid_request"
    default_status = 400


class Unauthorized(_StatusError):
    default_code = "unauthorized"
    default_status = 401


class Forbidden(_StatusError):
    default_code = "forbidden"
    default_status = 403


class TooLarge(_StatusError):
    default_code = "too_large"
    default_status = 413


class UnsupportedType(_StatusError):
    default_code = "unsupported_type"
    default_status = 415


class Overloaded(_StatusError):
    default_code = "overloaded"
    default_status = 429


class StorageFull(_StatusError):
    default_code = "storage_full"
    default_status = 507


class StorageFailed(_StatusError):
    """The data folder can't be written. Waiting doesn't help."""

    default_code = "internal_error"
    default_status = 500


class ServiceUnavailable(_StatusError):
    default_code = "service_unavailable"
    default_status = 503
