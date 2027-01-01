"""Searching only the documents whose metadata or dates match."""

from __future__ import annotations

import json
from typing import Any

import pytest

from margin.api import scoping
from tests.integration import api_support
from tests.integration.api_support import Api, Library

api = pytest.fixture(api_support.run_api)


@pytest.fixture
def library(api: Api) -> Library:
    library = api.library()
    for name, content, metadata in (
        ("old", b"The launch is in May.", {"team": "sales", "year": "2019"}),
        ("new", b"The launch is in June.", {"team": "sales", "year": "2026"}),
    ):
        api.ready_document(
            library, content=content, filename=f"{name}.txt", metadata=json.dumps(metadata)
        )
    api.sql("UPDATE versions SET created_at = '2019-01-01T00:00:00Z' WHERE filename = 'old.txt'")
    return library


def _post(api: Api, library: Library, path: str, **body: object) -> Any:
    return api.client.post(path, headers=library.reader, json={"question": "launch", **body})


def _found(api: Api, library: Library, wanted: dict[str, object], **body: object) -> set[str]:
    response = _post(api, library, "/v1/search", filter=wanted, **body)
    assert response.status_code == 200, response.text
    return {passage["document"] for passage in response.json()["passages"]}


@pytest.mark.parametrize(
    "wanted, names",
    [
        ({"metadata": {"team": "sales"}}, {"old.txt", "new.txt"}),
        ({"metadata": {"team": "sales", "year": "2026"}}, {"new.txt"}),
        ({"metadata": {"year": "2020"}}, set()),
        ({"updated_after": "2020-01-01T00:00:00Z"}, {"new.txt"}),
        ({"updated_before": "2020-01-01T00:00:00+02:00"}, {"old.txt"}),
        ({"metadata": {"year": "2026"}, "updated_before": "2020-01-01T00:00:00Z"}, set()),
    ],
)
def test_every_condition_must_hold(
    api: Api, library: Library, wanted: dict[str, object], names: set[str]
) -> None:
    assert _found(api, library, wanted) == names


def test_listed_documents_are_narrowed_further(api: Api, library: Library) -> None:
    items = api.client.get("/v1/documents", headers=library.reader).json()["items"]
    old = next(item["id"] for item in items if item["filename"] == "old.txt")
    assert _found(api, library, {"metadata": {"team": "sales"}}, document_ids=[old]) == {"old.txt"}


@pytest.mark.parametrize("stream", [False, True])
def test_no_match_is_an_honest_answer_without_a_model(
    api: Api, library: Library, stream: bool
) -> None:
    response = _post(
        api, library, "/v1/answers", filter={"metadata": {"year": "1999"}}, stream=stream
    )
    assert response.status_code == 200, response.text
    assert api.models.chat_calls == 0
    if stream:
        assert '"answered": false' in response.text
    else:
        assert response.json()["answered"] is False


@pytest.mark.parametrize(
    "wanted",
    [
        {},
        {"metadata": {}},
        {"metdata": {"team": "sales"}},
        {"metadata": {"team": 3}},
        {"metadata": {"team": "a\x00b"}},
        {"updated_after": "2020-01-01T00:00:00"},
    ],
)
def test_a_filter_that_cannot_work_is_refused(
    api: Api, library: Library, wanted: dict[str, object]
) -> None:
    assert _post(api, library, "/v1/search", filter=wanted).status_code == 422


def test_a_filter_that_narrows_nothing_down_is_refused(
    api: Api, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scoping, "MAX_FILTERED_DOCUMENTS", 1)
    response = _post(api, library, "/v1/search", filter={"metadata": {"team": "sales"}})
    assert response.status_code == 400
    assert "narrow it down" in response.json()["message"]
