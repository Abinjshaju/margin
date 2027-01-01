"""What the client sends, returns and raises."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import FakeMargin

from margin_client import (
    ApiError,
    Citation,
    ImportFailed,
    ImportTimeout,
    Margin,
    MarginError,
    MarginUnreachable,
)

Build = Callable[..., dict[str, Any]]


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Time passes only by sleeping."""
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    monkeypatch.setattr(time, "monotonic", lambda: sum(slept))
    return slept


def test_the_key_travels_in_the_header_only(fake: FakeMargin, margin: Margin) -> None:
    fake.reply({"id": "library-1", "name": "docs", "can_write": True, "added_later": 1})

    assert margin.library().name == "docs"

    request = fake.requests[0]
    assert str(request.url) == "http://margin.test/v1/library"
    assert request.headers["Authorization"] == "Bearer margin_secret"


def test_from_env_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARGIN_KEY", raising=False)

    with pytest.raises(MarginError, match="key is needed"):
        Margin.from_env()


def test_ask_returns_the_answer_with_its_sources(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    fake.reply(answer)

    result = margin.ask("When is the launch?")

    assert result.answer == "The launch is in May [1]."
    assert result.citations == [Citation(**answer["citations"][0])]
    assert fake.body() == {"question": "When is the launch?", "limit": 8}


def test_an_empty_document_filter_is_not_dropped(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    fake.reply({"passages": [], "reranked": None})
    margin.search("launch", document_ids=[])
    assert fake.body()["document_ids"] == []

    fake.replies.clear()
    fake.reply(answer)
    margin.ask("launch", document_ids=["doc-1"], limit=3)
    assert fake.body() == {"question": "launch", "document_ids": ["doc-1"], "limit": 3}


def test_add_uploads_waits_and_returns_the_finished_document(
    fake: FakeMargin,
    margin: Margin,
    job: Build,
    document: Build,
    sleeps: list[float],
    tmp_path: Path,
) -> None:
    path = tmp_path / "plan.txt"
    path.write_text("The launch is in May.")
    accepted = {"document": document(status="importing"), "job": job()}
    fake.reply(accepted, job(), job(status="ready"), document())

    added = margin.add(path, source_id="ticket-1", metadata={"team": "launch"})

    assert added.status == "ready"
    assert sleeps == [1]
    sent = fake.requests[0].content
    for part in (
        b'filename="plan.txt"',
        b"The launch is in May.",
        b"ticket-1",
        b'{"team": "launch"}',
    ):
        assert part in sent
    assert b"source_url" not in sent


def test_upload_takes_bytes_and_an_idempotency_key(
    fake: FakeMargin, margin: Margin, job: Build, document: Build
) -> None:
    fake.reply({"document": document(), "job": job()})

    margin.upload(b"text", filename="note.txt", idempotency_key="note-1")

    assert fake.requests[0].headers["Idempotency-Key"] == "note-1"
    with pytest.raises(ValueError, match="filename"):
        margin.upload(b"text")


def test_a_failed_import_says_why(fake: FakeMargin, margin: Margin, job: Build) -> None:
    fake.reply(job(status="failed", reason={"code": "no_text", "message": "No text found."}))

    with pytest.raises(ImportFailed, match="No text found."):
        margin.wait("job-1")


def test_waiting_survives_an_outage(fake: FakeMargin, margin: Margin, job: Build) -> None:
    fake.reply(httpx.ConnectError("refused"), httpx.Response(503), httpx.Response(429))
    fake.reply(job(status="ready"))

    assert margin.wait("job-1").status == "ready"
    assert len(fake.requests) == 4


def test_waiting_ends_with_the_last_known_reason(
    fake: FakeMargin, margin: Margin, job: Build, sleeps: list[float]
) -> None:
    fake.reply(job(status="queued", reason={"code": "model", "message": "The model is off."}))

    with pytest.raises(ImportTimeout, match="20 seconds: The model is off."):
        margin.wait("job-1", timeout=20)
    assert sleeps == [1] * 10 + [5, 5]


def test_each_request_gets_only_the_time_that_is_left(
    fake: FakeMargin, job: Build, sleeps: list[float]
) -> None:
    fake.reply(job())
    answer_at_once = fake.handle

    def slowly(request: httpx.Request) -> httpx.Response:
        sleeps.append(8)
        return answer_at_once(request)

    http = httpx.Client(transport=httpx.MockTransport(slowly))
    slow = Margin("http://margin.test", "margin_secret", http_client=http)

    with pytest.raises(ImportTimeout):
        slow.wait("job-1", timeout=9.5)
    assert [request.extensions["timeout"]["read"] for request in fake.requests] == [9.5, 0.5]


def test_a_wait_shorter_than_a_pause_ends_on_time(
    fake: FakeMargin, margin: Margin, job: Build, sleeps: list[float]
) -> None:
    fake.reply(job())

    with pytest.raises(ImportTimeout):
        margin.wait("job-1", timeout=0.25)
    assert sleeps == [0.25]
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "key", ["margin_secret\nstray", "margin_secret other", "margin_secr\u00e9t"]
)
def test_a_damaged_key_is_refused_without_repeating_it(key: str) -> None:
    with pytest.raises(MarginError, match="stray character") as caught:
        Margin("http://margin.test", key)
    assert "secr" not in str(caught.value)


def test_waiting_stops_at_once_on_a_refused_key(fake: FakeMargin, margin: Margin) -> None:
    fake.reply(
        httpx.Response(401, json={"code": "unauthorized", "message": "No", "request_id": "r"})
    )

    with pytest.raises(ApiError):
        margin.wait("job-1")
    assert len(fake.requests) == 1


def test_documents_follows_every_page(fake: FakeMargin, margin: Margin, document: Build) -> None:
    fake.reply(
        {"items": [document(id="b")], "next_cursor": "next=="},
        {"items": [document(id="a")], "next_cursor": None},
    )

    assert [item.id for item in margin.documents(status="ready")] == ["b", "a"]
    assert [dict(request.url.params) for request in fake.requests] == [
        {"status": "ready", "limit": "100"},
        {"status": "ready", "limit": "100", "cursor": "next=="},
    ]


def test_an_id_cannot_leave_its_place_in_the_path(fake: FakeMargin, margin: Margin) -> None:
    fake.reply(httpx.Response(404))

    with pytest.raises(ApiError):
        margin.document("../library")
    assert fake.requests[0].url.raw_path == b"/v1/documents/..%2Flibrary"


def test_errors_keep_what_margin_said(fake: FakeMargin, margin: Margin) -> None:
    body = {"code": "forbidden", "message": "This key can only read", "request_id": "req-1"}
    fake.reply(httpx.Response(403, json=body))

    with pytest.raises(ApiError, match="can only read") as caught:
        margin.delete("doc-1")
    assert (caught.value.status, caught.value.code) == (403, "forbidden")
    assert caught.value.request_id == "req-1"


@pytest.mark.parametrize(
    "reply", [httpx.Response(502, text="<html>"), httpx.Response(502, json=[])]
)
def test_a_proxy_error_page_is_still_an_api_error(
    fake: FakeMargin, margin: Margin, reply: httpx.Response
) -> None:
    fake.reply(reply)

    with pytest.raises(ApiError, match="502"):
        margin.library()


def test_no_connection_names_the_address(fake: FakeMargin, margin: Margin) -> None:
    fake.reply(httpx.ConnectError("refused"))

    with pytest.raises(MarginUnreachable, match="http://margin.test: refused"):
        margin.library()


def test_filters_and_fresh_are_sent_only_when_given(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    fake.reply(answer)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    margin.ask("launch", filter={"metadata": {"team": "a"}, "updated_after": since}, fresh=True)
    assert fake.body()["filter"] == {
        "metadata": {"team": "a"},
        "updated_after": "2026-01-01T00:00:00+00:00",
    }
    assert fake.body()["fresh"] is True

    margin.ask("launch", filter={})
    assert fake.body()["filter"] == {}, "a lost filter must be refused, not ignored"


def test_what_margin_says_about_an_answer_is_kept(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    older = {name: answer[name] for name in ("answer", "citations", "reranked")}
    fake.reply(older)
    assert margin.ask("launch").cached is None

    fake.replies.clear()
    fake.reply({**answer, "answered": False, "invalid_citations": [7], "cached": "similar"})
    result = margin.ask("launch")
    assert (result.answered, result.invalid_citations, result.cached) == (False, [7], "similar")


def test_the_library_names_the_groups_of_the_key(fake: FakeMargin, margin: Margin) -> None:
    fake.reply({"id": "l", "name": "docs", "can_write": False, "access": ["hr"]})
    assert margin.library().access == ["hr"]


def test_access_groups_travel_with_the_upload(
    fake: FakeMargin, margin: Margin, document: Build, job: Build
) -> None:
    fake.reply({"document": document(access=["hr"]), "job": job()})
    upload = margin.upload(b"Pay", filename="pay.txt", access=["finance", "hr"])
    assert b"finance,hr" in fake.requests[-1].content
    assert upload.document.access == ["hr"]
