"""No route may show, change or even confirm the existence of another library's data."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import pytest

from tests.integration import api_support
from tests.integration.api_support import Api, Library

api = pytest.fixture(api_support.run_api)


@dataclass(frozen=True)
class Owned:
    library: Library
    document_id: str
    version_id: str
    job_id: str


def _owned(api: Api) -> Owned:
    """Both libraries upload exactly the same thing under the same names and keys."""
    library = api.library()
    response = api.upload(
        {**library.writer, "Idempotency-Key": "same-key"},
        content=b"The launch is planned for May.",
        source_id="same-source",
    )
    assert response.status_code == 202, response.text
    api.drain()
    body = response.json()
    return Owned(library, body["document"]["id"], body["document"]["version_id"], body["job"]["id"])


# (method, documented path) -> how to ask for something with a given set of IDs
_BY_ID = {
    ("get", "/v1/documents/{document_id}"): lambda api, me, ids: api.client.get(
        f"/v1/documents/{ids.document_id}", headers=me.library.writer
    ),
    ("delete", "/v1/documents/{document_id}"): lambda api, me, ids: api.client.delete(
        f"/v1/documents/{ids.document_id}", headers=me.library.writer
    ),
    ("get", "/v1/documents/{document_id}/file"): lambda api, me, ids: api.client.get(
        f"/v1/documents/{ids.document_id}/file", headers=me.library.writer
    ),
    ("get", "/v1/jobs/{job_id}"): lambda api, me, ids: api.client.get(
        f"/v1/jobs/{ids.job_id}", headers=me.library.writer
    ),
    ("post", "/v1/search"): lambda api, me, ids: api.client.post(
        "/v1/search",
        headers=me.library.writer,
        json={"question": "launch", "document_ids": [ids.document_id]},
    ),
    ("post", "/v1/answers"): lambda api, me, ids: api.client.post(
        "/v1/answers",
        headers=me.library.writer,
        json={"question": "launch", "document_ids": [ids.document_id], "stream": True},
    ),
}
# Routes that take no ID of anything; the tests below cover what they return.
_WITHOUT_ID = {
    ("get", "/v1/library"),
    ("get", "/v1/documents"),
    ("post", "/v1/documents"),
}
_PUBLIC = {("get", "/health"), ("get", "/ready")}


def test_every_route_is_covered_here(api: Api) -> None:
    documented = {
        (method, path)
        for path, operations in api.app.openapi()["paths"].items()
        for method in operations
    }
    assert documented == set(_BY_ID) | _WITHOUT_ID | _PUBLIC


def test_foreign_ids_look_exactly_like_ids_that_do_not_exist(api: Api) -> None:
    mine, theirs = _owned(api), _owned(api)
    nobody = Owned(mine.library, str(uuid4()), str(uuid4()), str(uuid4()))

    for route, ask in _BY_ID.items():
        foreign = ask(api, mine, theirs)
        missing = ask(api, mine, nobody)
        assert foreign.status_code == missing.status_code == 404, (route, foreign.text)
        assert {**foreign.json(), "request_id": None} == {**missing.json(), "request_id": None}

    assert len(api.sql("SELECT 1 FROM documents WHERE deleted_at IS NULL")) == 2
    assert api.sql("SELECT 1 FROM jobs WHERE kind = 'delete'") == []


def test_a_foreign_version_of_my_own_document_is_not_served(api: Api) -> None:
    mine, theirs = _owned(api), _owned(api)

    response = api.client.get(
        f"/v1/documents/{mine.document_id}/file?version_id={theirs.version_id}",
        headers=mine.library.reader,
    )

    assert response.status_code == 404


def test_identical_uploads_stay_separate_and_listed_separately(api: Api) -> None:
    mine, theirs = _owned(api), _owned(api)

    assert mine.document_id != theirs.document_id
    assert mine.job_id != theirs.job_id
    for owner in (mine, theirs):
        listed = api.client.get("/v1/documents", headers=owner.library.reader).json()
        assert [item["id"] for item in listed["items"]] == [owner.document_id]


def test_a_key_sees_only_its_own_library(api: Api) -> None:
    mine, theirs = api.library(), api.library()

    for library in (mine, theirs):
        for headers, can_write in ((library.writer, True), (library.reader, False)):
            body = api.client.get("/v1/library", headers=headers).json()
            assert set(body) == {"id", "name", "can_write", "access"}
            assert body["id"] == str(library.library_id)
            assert body["can_write"] is can_write
            assert body["name"].startswith("library-")


def test_search_and_answers_over_everything_stay_inside_the_library(api: Api) -> None:
    mine, theirs = _owned(api), _owned(api)
    body = {"question": "launch"}

    found = api.client.post("/v1/search", headers=mine.library.reader, json=body).json()
    answer = api.client.post("/v1/answers", headers=mine.library.reader, json=body).json()

    assert [p["document_id"] for p in found["passages"]] == [mine.document_id]
    assert [c["document_id"] for c in answer["citations"]] == [mine.document_id]
    assert theirs.document_id != mine.document_id
