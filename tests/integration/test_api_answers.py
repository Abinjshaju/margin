"""Cited answers, whole and streamed, through the real app."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import pytest

from margin.api.limits import Slots
from margin.services.generation import NO_CONTEXT_ANSWER
from tests.integration import api_support
from tests.integration.api_support import ANSWER_PARTS, Api, Library

api = pytest.fixture(api_support.run_api)

QUESTION = "When is the confidential launch?"


def _ask(api: Api, library: Library, **body: object):
    return api.client.post(
        "/v1/answers", headers=library.reader, json={"question": QUESTION, **body}
    )


def _events(text: str) -> list[tuple[str, Any]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.splitlines()
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def _library_with_a_document(api: Api) -> Library:
    library = api.library()
    api.ready_document(library, source_url="https://example.com/plan")
    return library


def test_an_answer_cites_the_version_and_source_it_used(api: Api) -> None:
    library = _library_with_a_document(api)

    response = _ask(api, library)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "answer",
        "citations",
        "reranked",
        "keyword_only",
        "answered",
        "invalid_citations",
        "grounded",
        "cached",
    }
    assert body["answer"] == "".join(ANSWER_PARTS)
    [citation] = body["citations"]
    [passage] = api.client.post(
        "/v1/search", headers=library.reader, json={"question": QUESTION}
    ).json()["passages"]
    assert citation["version_id"] == passage["version_id"]
    assert citation["document_id"] == passage["document_id"]
    assert citation["source_url"] == "https://example.com/plan"
    assert citation["source_id"] == 1


def test_a_stream_sends_status_citations_text_and_done(api: Api) -> None:
    library = _library_with_a_document(api)

    response = _ask(api, library, stream=True)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-request-id"]
    events = _events(response.text)
    assert [name for name, _ in events] == ["retrieval", "citations", "delta", "delta", "done"]
    assert "".join(data["text"] for name, data in events if name == "delta") == "".join(
        ANSWER_PARTS
    )


@pytest.mark.parametrize("stream", [False, True])
def test_no_passages_answers_without_calling_a_model(api: Api, stream: bool) -> None:
    response = _ask(api, api.library(), stream=stream)

    assert response.status_code == 200, response.text
    if stream:
        events = _events(response.text)
        assert events[1:3] == [("citations", []), ("delta", {"text": NO_CONTEXT_ANSWER})]
    else:
        assert response.json() == {
            "answer": NO_CONTEXT_ANSWER,
            "citations": [],
            "reranked": None,
            "keyword_only": False,
            "answered": False,
            "invalid_citations": [],
            "grounded": None,
            "cached": None,
        }
    assert api.models.chat_calls == 0


@pytest.mark.parametrize("stream", [False, True])
def test_an_embedding_outage_still_answers_from_matching_words(api: Api, stream: bool) -> None:
    library = _library_with_a_document(api)
    api.models.embedding_status = 503

    response = _ask(api, library, stream=stream)

    assert response.status_code == 200, response.text
    if stream:
        assert _events(response.text)[0] == ("retrieval", {"reranked": None, "keyword_only": True})
    else:
        assert response.json()["keyword_only"] is True
        assert response.json()["citations"]


@pytest.mark.parametrize("status", [401, 404, 429, 500])
def test_an_answering_model_outage_is_a_503(api: Api, status: int) -> None:
    library = _library_with_a_document(api)
    api.models.chat_status = status

    response = _ask(api, library)

    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
    assert "private provider detail" not in response.text


@pytest.mark.parametrize("failure", ["refused", "mid_answer"])
def test_a_failing_stream_ends_with_a_safe_error_event(api: Api, failure: str) -> None:
    library = _library_with_a_document(api)
    if failure == "refused":
        api.models.chat_status = 503
    else:
        api.models.break_stream = True

    response = _ask(api, library, stream=True)

    name, data = _events(response.text)[-1]
    assert name == "error"
    assert set(data) == {"code", "message", "request_id"}
    assert data["code"] == "service_unavailable"
    assert data["request_id"] == response.headers["x-request-id"]
    assert "private provider detail" not in response.text
    assert "event: done" not in response.text


def test_a_planning_outage_still_answers(api: Api) -> None:
    library = _library_with_a_document(api)
    api.models.planning_status = 503

    response = _ask(api, library)

    assert response.status_code == 200, response.text
    assert api.models.planning_calls == 1


@pytest.mark.parametrize("stream", [False, True])
def test_a_full_answer_queue_is_429_and_slots_come_back(api: Api, stream: bool) -> None:
    library = _library_with_a_document(api)
    slots = Slots(1, wait_seconds=0.05)
    api.app.state.answer_slots = slots

    api.call(slots.acquire)
    busy = _ask(api, library, stream=stream)
    assert busy.status_code == 429, busy.text
    assert busy.headers["retry-after"] == "10"
    api.call(_release, slots)

    # One slot: each of these only works if the one before gave it back.
    api.models.chat_status = 503
    _ask(api, library, stream=stream)
    api.models.chat_status = 200
    assert _ask(api, library, stream=stream).status_code == 200
    assert _ask(api, library, stream=stream).status_code == 200


async def _release(slots: Slots) -> None:
    slots.release()


async def _stream_directly(
    api: Api, library: Library, received: bytearray, hang_up: asyncio.Event
) -> None:
    """TestClient buffers whole responses, so talk to the app as a server would."""
    body = json.dumps({"question": QUESTION, "stream": True}).encode()
    headers = {**library.reader, "Content-Type": "application/json"}
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/answers",
        "raw_path": b"/v1/answers",
        "query_string": b"",
        "root_path": "",
        "server": ("testserver", 80),
        "client": ("testclient", 1),
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
    }
    sent_body = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        received.extend(message.get("body", b""))

    await api.app(scope, receive, send)


async def _until(received: bytearray, part: str) -> None:
    async with asyncio.timeout(5):
        while part.encode() not in received:
            await asyncio.sleep(0.01)


def test_the_stream_arrives_piece_by_piece(api: Api) -> None:
    library = _library_with_a_document(api)
    gate = api.models.gate = threading.Event()
    received = bytearray()

    async def scenario() -> None:
        task = asyncio.create_task(_stream_directly(api, library, received, asyncio.Event()))
        await _until(received, "event: delta")  # the citations hold the same words
        assert b"event: done" not in received
        gate.set()
        await asyncio.wait_for(task, 5)

    api.call(scenario)

    assert b"event: done" in received


def test_a_client_that_leaves_ends_the_model_stream_and_frees_the_slot(api: Api) -> None:
    library = _library_with_a_document(api)
    api.models.gate = threading.Event()
    api.app.state.answer_slots = Slots(1, wait_seconds=0.05)
    received = bytearray()

    async def scenario() -> None:
        hang_up = asyncio.Event()
        task = asyncio.create_task(_stream_directly(api, library, received, hang_up))
        await _until(received, "event: delta")  # the citations hold the same words
        hang_up.set()
        await asyncio.wait_for(task, 5)

    api.call(scenario)

    assert api.models.stream_abandoned.wait(5)
    api.models.gate = None
    assert _ask(api, library).status_code == 200


def test_logs_never_hold_the_key_the_question_or_document_text(
    api: Api, caplog: pytest.LogCaptureFixture
) -> None:
    library = _library_with_a_document(api)
    with caplog.at_level(logging.INFO):
        _ask(api, library)
        api.models.chat_status = 503
        _ask(api, library)
        _ask(api, library, stream=True)

    secret = library.reader["Authorization"].removeprefix("Bearer ")
    for private in (secret, "confidential", "planned for May"):
        assert private not in caplog.text
