"""Turn a multipart request into an Upload without holding the file in memory."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from starlette.datastructures import FormData, UploadFile
from starlette.requests import Request
from starlette.types import Message, Receive

from margin.errors import MarginError, TooLarge
from margin.imports.accept import MAX_UPLOAD_BYTES, Upload

MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
CHUNK_BYTES = 64 * 1024
_TEXT_FIELDS = ("source_id", "source_url", "metadata", "access")


def _unprocessable(message: str) -> MarginError:
    return MarginError("invalid_request", message, 422)


def _too_large() -> TooLarge:
    return TooLarge(f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES} bytes")


def _refuse_declared_oversize(request: Request) -> None:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise _too_large()


def _bounded(receive: Receive) -> Receive:
    """Stop a body that declared no length, or a false one, at the same limit."""
    seen = 0

    async def limited() -> Message:
        nonlocal seen
        message = await receive()
        seen += len(message.get("body", b""))
        if seen > MAX_BODY_BYTES:
            raise _too_large()
        return message

    return limited


def _fields(form: FormData) -> tuple[UploadFile, dict[str, str]]:
    file: UploadFile | None = None
    texts: dict[str, str] = {}
    seen: set[str] = set()
    for name, value in form.multi_items():
        if name in seen:
            raise _unprocessable(f"Field {name!r} was sent twice")
        seen.add(name)
        if name == "file" and isinstance(value, UploadFile):
            file = value
        elif name in _TEXT_FIELDS and isinstance(value, str):
            texts[name] = value
        else:
            raise _unprocessable(f"Unexpected form field {name!r}")
    if file is None:
        raise _unprocessable("The form needs a file field named 'file'")
    return file, texts


def _metadata(raw: str | None) -> dict[str, str] | None:
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise _unprocessable("metadata must be a JSON object") from exc
    if not isinstance(value, dict) or not all(isinstance(item, str) for item in value.values()):
        raise _unprocessable("metadata must be a JSON object with text values")
    return value


def _access(raw: str | None) -> tuple[str, ...] | None:
    return None if raw is None else tuple(raw.split(","))


async def _chunks(file: UploadFile) -> AsyncIterator[bytes]:
    while chunk := await file.read(CHUNK_BYTES):
        yield chunk


@asynccontextmanager
async def read_upload(request: Request) -> AsyncIterator[Upload]:
    """The parser spools the file to disk; it is removed when the block ends."""
    _refuse_declared_oversize(request)
    bounded = Request(request.scope, _bounded(request.receive))
    async with bounded.form() as form:
        file, texts = _fields(form)
        yield Upload(
            chunks=_chunks(file),
            filename=file.filename or "",
            source_id=texts.get("source_id"),
            source_url=texts.get("source_url"),
            metadata=_metadata(texts.get("metadata")),
            access=_access(texts.get("access")),
            idempotency_key=request.headers.get("idempotency-key"),
        )
