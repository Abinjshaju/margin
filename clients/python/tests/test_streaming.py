"""Answers that arrive piece by piece."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from conftest import FakeMargin

from margin_client import ApiError, Margin, MarginError, MarginUnreachable


def event(name: str, data: Any) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@pytest.fixture
def opening(answer: dict[str, Any]) -> bytes:
    return event("retrieval", {"reranked": True}) + event("citations", answer["citations"])


def test_citations_come_first_then_the_text(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any], opening: bytes
) -> None:
    # U+2028 looks like a line end to many line readers.
    pieces = event("delta", {"text": "In\u2028"}) + event("delta", {"text": "May [1]."})
    fake.reply(httpx.Response(200, content=opening + pieces + event("done", {})))

    with margin.stream("When?") as stream:
        assert [citation.page for citation in stream.citations] == [2]
        assert stream.answer == ""
        assert list(stream) == ["In\u2028", "May [1]."]
        assert stream.finish().answer == "In\u2028May [1]."

    assert fake.body()["stream"] is True


def test_events_may_be_cut_anywhere(fake: FakeMargin, margin: Margin, opening: bytes) -> None:
    whole = (opening + event("delta", {"text": "Für Mai"}) + event("done", {})).replace(
        b"\n", b"\r\n"
    )
    fake.reply(httpx.Response(200, content=(whole[i : i + 1] for i in range(len(whole)))))

    with margin.stream("When?") as stream:
        assert stream.finish().answer == "Für Mai"


def test_a_failure_while_writing_is_raised(
    fake: FakeMargin, margin: Margin, opening: bytes
) -> None:
    error = {"code": "service_unavailable", "message": "The model stopped", "request_id": "req-2"}
    fake.reply(
        httpx.Response(
            200, content=opening + event("delta", {"text": "In"}) + event("error", error)
        )
    )

    with (
        margin.stream("When?") as stream,
        pytest.raises(ApiError, match="The model stopped") as caught,
    ):
        list(stream)
    assert stream.answer == "In"
    assert caught.value.request_id == "req-2"


def test_an_answer_that_just_ends_is_not_passed_off_as_complete(
    fake: FakeMargin, margin: Margin, opening: bytes
) -> None:
    fake.reply(httpx.Response(200, content=opening + event("delta", {"text": "In"})))

    with (
        margin.stream("When?") as stream,
        pytest.raises(MarginError, match="before it was complete"),
    ):
        list(stream)


def test_a_lost_connection_is_named(fake: FakeMargin, margin: Margin, opening: bytes) -> None:
    def broken() -> Iterator[bytes]:
        yield opening
        raise httpx.ReadError("reset")

    fake.reply(httpx.Response(200, content=broken()))

    with margin.stream("When?") as stream, pytest.raises(MarginUnreachable):
        list(stream)


def test_a_refusal_comes_before_the_stream(fake: FakeMargin, margin: Margin) -> None:
    body = {"code": "not_found", "message": "Document not found", "request_id": "req-3"}
    fake.reply(httpx.Response(404, json=body))

    with pytest.raises(ApiError, match="Document not found"), margin.stream("When?"):
        pytest.fail("the stream must not open")


def test_errors_of_the_caller_are_left_alone(
    fake: FakeMargin, margin: Margin, opening: bytes
) -> None:
    fake.reply(httpx.Response(200, content=opening + event("done", {})))

    with pytest.raises(httpx.ConnectError), margin.stream("When?"):
        raise httpx.ConnectError("something else of the caller's")


def test_the_finished_answer_knows_what_the_stream_said(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    status = {"reranked": True, "keyword_only": True, "cached": "exact"}
    content = (
        event("retrieval", status)
        + event("citations", answer["citations"])
        + event("delta", {"text": "May [9]."})
        + event("done", {"answered": True, "invalid_citations": [9], "grounded": False})
    )
    fake.reply(httpx.Response(200, content=content))
    with margin.stream("launch") as stream:
        result = stream.finish()
    assert (result.keyword_only, result.cached) == (True, "exact")
    assert (result.invalid_citations, result.grounded) == ([9], False)
