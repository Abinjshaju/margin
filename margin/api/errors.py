"""Every failure leaves the API as {code, message, request_id}."""

from __future__ import annotations

import logging
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from margin.api.schemas import ErrorBody
from margin.errors import MarginError

logger = logging.getLogger(__name__)

RETRY_AFTER_SECONDS = 10
UNEXPECTED_MESSAGE = "Something went wrong."
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorBody}
    for status in (400, 401, 403, 404, 409, 413, 415, 422, 429, 500, 503, 507)
}
_HTTP_ERRORS = {
    400: ("invalid_request", "The request body could not be read"),
    404: ("not_found", "Not found"),
    405: ("method_not_allowed", "Method not allowed"),
}


@dataclass(frozen=True)
class Problem:
    status: int
    code: str
    message: str

    def body(self, request_id: str) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "request_id": request_id}


def describe(exc: BaseException, request_id: str) -> Problem:
    """What a client may be told. Anything unexpected is logged and kept to ourselves."""
    if isinstance(exc, MarginError):
        if exc.status >= 500:
            logger.warning("%s: %s [request_id=%s]", exc.code, exc.message, request_id)
        return Problem(exc.status, exc.code, exc.message)
    # The exception's own text may hold a question, document text or a key, so only its
    # type and where it was raised are logged.
    logger.error(
        "Unexpected %s [request_id=%s]\n%s",
        type(exc).__name__,
        request_id,
        "".join(traceback.format_tb(exc.__traceback__)),
    )
    return Problem(500, "internal_error", UNEXPECTED_MESSAGE)


def _respond(
    request_id: str, problem: Problem, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    sent = dict(headers or {})
    if problem.status == 401:
        sent["WWW-Authenticate"] = "Bearer"
    if problem.status == 429:
        sent["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return JSONResponse(problem.body(request_id), status_code=problem.status, headers=sent)


async def _margin_error(request: Request, exc: Exception) -> JSONResponse:
    return _respond(request.state.request_id, describe(exc, request.state.request_id))


def _validation_message(errors: Sequence[Any]) -> str:
    """Name the field; never repeat what was sent."""
    first = errors[0]
    if first["type"] == "json_invalid":
        return "The request body is not valid JSON"
    location = [str(part) for part in first["loc"][1:] if not isinstance(part, int)]
    return f"Invalid value for {'.'.join(location) or 'the request body'}"


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    problem = Problem(422, "invalid_request", _validation_message(exc.errors()))
    return _respond(request.state.request_id, problem)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    request_id = request.state.request_id
    if exc.status_code >= 500:
        logger.error("HTTP %s: %s [request_id=%s]", exc.status_code, exc.detail, request_id)
        problem = Problem(exc.status_code, "internal_error", UNEXPECTED_MESSAGE)
    else:
        code, message = _HTTP_ERRORS.get(exc.status_code, ("invalid_request", "Request refused"))
        problem = Problem(exc.status_code, code, message)
    return _respond(request_id, problem, exc.headers)


class CatchUnexpected:
    """Answer unhandled errors inside the CORS and request-ID layers, not outside them."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            request_id = scope["state"]["request_id"]
            problem = describe(exc, request_id)
            if started:
                return
            await _respond(request_id, problem)(scope, receive, send)


def install_handlers(app: FastAPI) -> None:
    app.add_exception_handler(MarginError, _margin_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(HTTPException, _http_error)
