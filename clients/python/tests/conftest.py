"""A stand-in for Margin that answers from a list and remembers what it was asked."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from margin_client import Margin

Reply = httpx.Response | Exception


class FakeMargin:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []

    def reply(self, *replies: Reply | dict[str, Any]) -> None:
        self.replies += [
            httpx.Response(200, json=reply) if isinstance(reply, dict) else reply
            for reply in replies
        ]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        # The last reply repeats.
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def body(self) -> Any:
        return json.loads(self.requests[-1].content)


@pytest.fixture
def fake() -> FakeMargin:
    return FakeMargin()


@pytest.fixture
def margin(fake: FakeMargin) -> Margin:
    http = httpx.Client(transport=httpx.MockTransport(fake.handle))
    return Margin("http://margin.test/", "margin_secret", http_client=http)


@pytest.fixture
def job() -> Callable[..., dict[str, Any]]:
    def build(**changes: Any) -> dict[str, Any]:
        return {
            "id": "job-1",
            "kind": "import",
            "document_id": "doc-1",
            "version_id": "version-1",
            "status": "processing",
            "phase": None,
            "done": 0,
            "total": 0,
            "reason": None,
            "next_attempt_at": None,
            "created_at": "2026-01-01T00:00:00Z",
            "finished_at": None,
        } | changes

    return build


@pytest.fixture
def document(job: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    def build(**changes: Any) -> dict[str, Any]:
        return {
            "id": "doc-1",
            "version_id": "version-1",
            "source_id": None,
            "source_url": None,
            "filename": "plan.txt",
            "media_type": "text/plain",
            "metadata": {},
            "status": "ready",
            "pages": 1,
            "passages": 1,
            "latest_job": job(status="ready"),
            "created_at": "2026-01-01T00:00:00Z",
        } | changes

    return build


@pytest.fixture
def answer() -> dict[str, Any]:
    return {
        "answer": "The launch is in May [1].",
        "citations": [
            {
                "source_id": 1,
                "document": "plan.pdf",
                "page": 2,
                "chunk_id": 4,
                "score": 0.97,
                "snippet": "The launch is planned for May.",
                "document_id": "doc-1",
                "version_id": "version-1",
                "source_url": None,
            }
        ],
        "reranked": True,
        "keyword_only": False,
        "answered": True,
        "invalid_citations": [],
        "grounded": None,
        "cached": None,
    }
