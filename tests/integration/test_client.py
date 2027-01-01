"""The published Python client against the real API."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from margin_client import ApiError, Margin

from tests.integration import api_support
from tests.integration.api_support import Api, Library

api = pytest.fixture(api_support.run_api)


class _ToApp(httpx.BaseTransport):
    """Hands requests to the app under test, whose test client is another HTTP library."""

    def __init__(self, api: Api) -> None:
        self._api = api

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._api.client.request(
            request.method,
            str(request.url),
            content=request.read(),
            headers=dict(request.headers),
        )
        return httpx.Response(
            response.status_code, headers=dict(response.headers), content=response.content
        )


def _client(api: Api, headers: dict[str, str]) -> Margin:
    key = headers["Authorization"].removeprefix("Bearer ")
    return Margin("http://testserver", key, http_client=httpx.Client(transport=_ToApp(api)))


@pytest.fixture
def library(api: Api) -> Library:
    return api.library()


@pytest.fixture
def worker(api: Api) -> Iterator[None]:
    """Does queued work in the background, as the worker container would."""
    stop = threading.Event()

    def work() -> None:
        while not stop.wait(0.1):
            api.drain()

    thread = threading.Thread(target=work)
    thread.start()
    yield
    stop.set()
    thread.join()


@pytest.mark.usefixtures("worker")
def test_from_a_file_to_a_cited_answer_and_gone_again(
    api: Api, library: Library, tmp_path: Path
) -> None:
    margin = _client(api, library.writer)
    path = tmp_path / "plan.txt"
    path.write_text("The launch is planned for May.")

    document = margin.add(path, source_id="ticket-1", metadata={"team": "launch"}, timeout=30)
    assert (document.status, document.pages) == ("ready", 1)
    assert document.metadata == {"team": "launch"}
    assert [item.id for item in margin.documents()] == [document.id]
    assert margin.download(document.id) == path.read_bytes()

    found = margin.search("When is the launch?")
    assert [passage.document_id for passage in found.passages] == [document.id]

    answer = margin.ask("When is the launch?", document_ids=[document.id])
    assert answer.answer == "The launch is in May [1]."
    assert [(c.source_id, c.document, c.page) for c in answer.citations] == [(1, "plan.txt", 1)]
    with margin.stream("When is the launch?") as stream:
        assert stream.finish() == answer

    margin.wait(margin.delete(document.id).id, timeout=30)
    assert list(margin.documents()) == []


def test_a_read_key_is_refused_with_margins_own_words(api: Api, library: Library) -> None:
    margin = _client(api, library.reader)

    assert margin.library().can_write is False
    with pytest.raises(ApiError, match="can only read") as caught:
        margin.upload(b"text", filename="note.txt")
    assert caught.value.status == 403
    assert caught.value.request_id


def test_an_empty_filter_searches_nothing(api: Api, library: Library) -> None:
    with pytest.raises(ApiError) as caught:
        _client(api, library.reader).ask("When is the launch?", document_ids=[])

    assert caught.value.status == 422
