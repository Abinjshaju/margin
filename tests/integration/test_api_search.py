"""Search over a library, through the real app."""

from __future__ import annotations

from uuid import uuid4

import pytest

from margin.api.limits import Slots
from tests.integration import api_support
from tests.integration.api_support import Api, Library

api = pytest.fixture(api_support.run_api)


def _search(api: Api, library: Library, **body: object):
    return api.client.post(
        "/v1/search", headers=library.reader, json={"question": "When is the launch?", **body}
    )


def test_passages_name_their_document_version_and_source(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(library, source_url="https://example.com/plan")
    version_id = api.client.get(f"/v1/documents/{document_id}", headers=library.reader).json()[
        "version_id"
    ]

    response = _search(api, library)

    assert response.status_code == 200, response.text
    [passage] = response.json()["passages"]
    assert passage == {
        "document_id": document_id,
        "version_id": version_id,
        "document": "plan.txt",
        "page": 1,
        "passage": passage["passage"],
        "score": passage["score"],
        "text": "The launch is planned for May.",
        "source_url": "https://example.com/plan",
    }
    assert api.models.chat_calls == 0
    assert api.models.planning_calls == 0


def test_limit_and_document_ids_narrow_the_result(api: Api) -> None:
    library = api.library()
    first = api.ready_document(library, source_id="a", content=b"alpha launch")
    api.ready_document(library, source_id="b", content=b"beta launch")

    everything = _search(api, library).json()
    limited = _search(api, library, limit=1).json()
    only_first = _search(api, library, document_ids=[first, first]).json()

    assert len(everything["passages"]) == 2
    assert everything["reranked"] is True
    assert len(limited["passages"]) == 1
    assert [p["document_id"] for p in only_first["passages"]] == [first]


def test_an_empty_library_returns_no_passages(api: Api) -> None:
    response = _search(api, api.library())
    assert response.status_code == 200, response.text
    assert response.json()["passages"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"document_ids": []},
        {"document_ids": [str(uuid4()) for _ in range(101)]},
        {"limit": 0},
        {"limit": 21},
        {"question": ""},
        {"document_id": str(uuid4())},
    ],
)
def test_invalid_requests_are_422_and_name_the_field(api: Api, body: dict[str, object]) -> None:
    response = _search(api, api.library(), **body)
    assert response.status_code == 422, response.text
    assert next(iter(body)) in response.json()["message"]


@pytest.mark.parametrize("unavailable", ["unknown", "not_yet_published"])
def test_one_unavailable_document_refuses_the_whole_request(api: Api, unavailable: str) -> None:
    library = api.library()
    known = api.ready_document(library, source_id="a")
    other = str(uuid4())
    if unavailable == "not_yet_published":
        other = api.upload(library.writer, content=b"waiting").json()["document"]["id"]

    response = _search(api, library, document_ids=[known, other])

    assert (response.status_code, response.json()["code"]) == (404, "not_found")


def test_an_embedding_outage_still_finds_matching_words(api: Api) -> None:
    library = api.library()
    api.ready_document(library)
    api.models.embedding_status = 503

    response = _search(api, library)

    assert response.status_code == 200, response.text
    assert response.json()["keyword_only"] is True
    assert len(response.json()["passages"]) == 1


def test_an_index_outage_is_a_503(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    library = api.library()
    api.ready_document(library)
    _break_the_index(api, monkeypatch)

    response = _search(api, library)

    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")


def _break_the_index(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(*_: object, **__: object) -> None:
        raise OSError("private address")

    monkeypatch.setattr(api.engine.qdrant, "query_points", refuse)


def test_a_full_search_queue_is_429_and_slots_come_back(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = api.library()
    api.ready_document(library)
    slots = Slots(1, wait_seconds=0.05)
    api.app.state.search_slots = slots

    api.call(slots.acquire)
    busy = _search(api, library)
    assert busy.status_code == 429, busy.text
    assert busy.headers["retry-after"] == "10"
    api.call(_release, slots)

    with monkeypatch.context() as outage:
        _break_the_index(api, outage)
        assert _search(api, library).status_code == 503
    assert _search(api, library).status_code == 200


async def _release(slots: Slots) -> None:
    slots.release()
