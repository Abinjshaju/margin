"""The client: one method for each thing Margin's API can do."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import quote

import httpx

from margin_client.errors import (
    ApiError,
    ImportFailed,
    ImportTimeout,
    MarginError,
    MarginUnreachable,
)
from margin_client.models import Answer, Document, DocumentPage, Job, Library, SearchResult, Upload
from margin_client.streaming import AnswerStream

DEFAULT_URL = "http://localhost:8000"
DEFAULT_LIMIT = 8
# A local model can take minutes for one answer.
_TIMEOUT = httpx.Timeout(300, connect=10)
_FIRST_POLLS = 10
_POLL_TIMEOUT = 30.0
_KEY = re.compile(r"[\x21-\x7e]+")


class Margin:
    """One library of a running Margin. The key decides which one.

    `http_client` replaces the built-in HTTP client, for a proxy or a test.
    It can be shared between threads.
    """

    def __init__(self, url: str, key: str, *, http_client: httpx.Client | None = None) -> None:
        key = key.strip()
        if not key:
            raise MarginError("A Margin key is needed; create one with 'margin key create LIBRARY'")
        # The HTTP library would repeat a header it can't send, key included, in its error.
        if not _KEY.fullmatch(key):
            raise MarginError("The Margin key holds a space, line break or other stray character")
        self._url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {key}"}
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(timeout=_TIMEOUT)

    @classmethod
    def from_env(cls) -> Margin:
        """Use MARGIN_KEY and MARGIN_URL (default http://localhost:8000)."""
        return cls(os.environ.get("MARGIN_URL") or DEFAULT_URL, os.environ.get("MARGIN_KEY", ""))

    def __enter__(self) -> Margin:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    # Documents

    def library(self) -> Library:
        """The library this key opens, and whether the key may add and delete."""
        data = self._json("GET", "/v1/library")
        return Library(id=data["id"], name=data["name"], can_write=data["can_write"])

    def add(
        self, file: str | os.PathLike[str] | bytes, *, timeout: float = 600, **details: Any
    ) -> Document:
        """Upload a file and wait until it can be searched. Takes what `upload` takes."""
        upload = self.upload(file, **details)
        self.wait(upload.job.id, timeout=timeout)
        return self.document(upload.document.id)

    def upload(
        self,
        file: str | os.PathLike[str] | bytes,
        *,
        filename: str | None = None,
        source_id: str | None = None,
        source_url: str | None = None,
        metadata: Mapping[str, str] | None = None,
        access: Sequence[str] | None = None,
        idempotency_key: str | None = None,
    ) -> Upload:
        """Send a PDF, .txt or .md file and return at once; Margin imports it in the background.

        `file` is a path, or the content as bytes with a `filename`. Sending the same
        `source_id` again replaces that document. `access` names the groups that may see it;
        a key that holds several groups has to say.
        """
        if isinstance(file, bytes):
            if filename is None:
                raise ValueError("Content given as bytes needs a filename")
            content = file
        else:
            path = Path(file)
            content, filename = path.read_bytes(), filename or path.name
        form = {
            "source_id": source_id,
            "source_url": source_url,
            "metadata": None if metadata is None else json.dumps(dict(metadata)),
            "access": None if access is None else ",".join(access),
        }
        return Upload.parse(
            self._json(
                "POST",
                "/v1/documents",
                files={"file": (filename, content)},
                data={name: value for name, value in form.items() if value is not None},
                headers={"Idempotency-Key": idempotency_key} if idempotency_key else {},
            )
        )

    def wait(self, job_id: str, *, timeout: float = 600) -> Job:
        """Wait for an import or a deletion. A short outage of Margin is waited out.

        `timeout` decides when to stop asking. An answer already arriving is still read, and a
        job it reports as finished counts even if the limit has just passed.
        """
        deadline = time.monotonic() + timeout
        note = "is the worker running?"
        polls = 0
        while (left := deadline - time.monotonic()) > 0:
            try:
                job = self._job(job_id, timeout=min(left, _POLL_TIMEOUT))
            except MarginError as error:
                if not _may_pass(error):
                    raise
                note = str(error)
            else:
                if job.status == "ready":
                    return job
                if job.status == "failed":
                    raise ImportFailed(job.reason.message if job.reason else "The import failed")
                if job.reason:
                    note = job.reason.message
            polls += 1
            pause = 1 if polls <= _FIRST_POLLS else 5
            time.sleep(max(0, min(pause, deadline - time.monotonic())))
        raise ImportTimeout(f"Not finished after {timeout:g} seconds: {note}")

    def job(self, job_id: str) -> Job:
        return self._job(job_id)

    def _job(self, job_id: str, **request: Any) -> Job:
        return Job.parse(self._json("GET", f"/v1/jobs/{_part(job_id)}", **request))

    def document(self, document_id: str) -> Document:
        return Document.parse(self._json("GET", f"/v1/documents/{_part(document_id)}"))

    def documents(self, *, status: str | None = None) -> Iterator[Document]:
        """Every document, newest first, loaded as you go."""
        cursor = None
        while True:
            page = self.document_page(status=status, cursor=cursor, limit=100)
            yield from page.items
            cursor = page.next_cursor
            if cursor is None:
                return

    def document_page(
        self, *, status: str | None = None, cursor: str | None = None, limit: int = 50
    ) -> DocumentPage:
        query = {"status": status, "cursor": cursor, "limit": limit}
        given = {name: value for name, value in query.items() if value is not None}
        return DocumentPage.parse(self._json("GET", "/v1/documents", params=given))

    def download(self, document_id: str, *, version_id: str | None = None) -> bytes:
        """The original file, or an older version of it that a citation names."""
        params = {"version_id": version_id} if version_id else {}
        return self._send("GET", f"/v1/documents/{_part(document_id)}/file", params=params).content

    def delete(self, document_id: str) -> Job:
        """Remove a document. It is gone from search at once."""
        return Job.parse(self._json("DELETE", f"/v1/documents/{_part(document_id)}")["job"])

    # Questions. Without `document_ids` and `filter` the whole library is searched.
    # `filter` takes "metadata", "updated_after" and "updated_before"; every one must hold.
    # `fresh` does the work again even if Margin answered the same request before.

    def search(
        self,
        question: str,
        *,
        document_ids: list[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        limit: int = DEFAULT_LIMIT,
        fresh: bool = False,
    ) -> SearchResult:
        """The best matching passages, without a written answer."""
        body = _question(question, document_ids, filter, limit, fresh)
        return SearchResult.parse(self._json("POST", "/v1/search", json=body))

    def ask(
        self,
        question: str,
        *,
        document_ids: list[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        limit: int = DEFAULT_LIMIT,
        fresh: bool = False,
    ) -> Answer:
        """An answer with numbered sources."""
        body = _question(question, document_ids, filter, limit, fresh)
        return Answer.parse(self._json("POST", "/v1/answers", json=body))

    @contextmanager
    def stream(
        self,
        question: str,
        *,
        document_ids: list[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        limit: int = DEFAULT_LIMIT,
        fresh: bool = False,
    ) -> Iterator[AnswerStream]:
        """Like `ask`, but the text arrives while it is written."""
        body = {**_question(question, document_ids, filter, limit, fresh), "stream": True}
        request = self._http.build_request(
            "POST", f"{self._url}/v1/answers", json=body, headers=self._headers
        )
        with self._reaching_margin():
            response = self._http.send(request, stream=True)
        try:
            if not response.is_success:
                with self._reaching_margin():
                    response.read()
                raise _error_from(response)
            yield AnswerStream(self._chunks(response))
        finally:
            response.close()

    def _chunks(self, response: httpx.Response) -> Iterator[bytes]:
        with self._reaching_margin():
            yield from response.iter_bytes()

    # HTTP

    def _json(self, method: str, path: str, **request: Any) -> Any:
        return self._send(method, path, **request).json()

    def _send(
        self, method: str, path: str, *, headers: Mapping[str, str] | None = None, **request: Any
    ) -> httpx.Response:
        with self._reaching_margin():
            response = self._http.request(
                method,
                f"{self._url}{path}",
                headers={**self._headers, **(headers or {})},
                **request,
            )
        if not response.is_success:
            raise _error_from(response)
        return response

    @contextmanager
    def _reaching_margin(self) -> Iterator[None]:
        try:
            yield
        except httpx.TransportError as error:
            reason = str(error) or type(error).__name__
            raise MarginUnreachable(f"No answer from Margin at {self._url}: {reason}") from error


def _part(identifier: str) -> str:
    """An ID as one part of a path, whatever it contains."""
    return quote(identifier, safe="")


def _question(
    question: str,
    document_ids: list[str] | None,
    filter: Mapping[str, Any] | None,
    limit: int,
    fresh: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {"question": question, "limit": limit}
    # An empty list is sent on: Margin refuses it, so a lost filter never widens a search.
    if document_ids is not None:
        body["document_ids"] = document_ids
    if filter is not None:
        body["filter"] = {
            name: value.isoformat() if isinstance(value, datetime) else value
            for name, value in filter.items()
        }
    if fresh:
        body["fresh"] = True
    return body


def _error_from(response: httpx.Response) -> ApiError:
    try:
        body = response.json()
    except ValueError:
        body = None  # Not from Margin itself, such as a proxy's error page.
    if not isinstance(body, dict):
        body = {}
    return ApiError(
        body.get("message") or f"Request failed ({response.status_code})",
        status=response.status_code,
        code=body.get("code"),
        request_id=body.get("request_id") or response.headers.get("X-Request-ID"),
    )


def _may_pass(error: MarginError) -> bool:
    if isinstance(error, ApiError):
        return error.status == 429 or error.status >= 500
    return isinstance(error, MarginUnreachable)
