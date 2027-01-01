"""A stored response is reused only for the same reader, the same question and the same library."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from margin.services import response_caching
from margin.storage import response_cache
from tests.integration import api_support
from tests.integration.api_support import Api, Library

plain_api = pytest.fixture(api_support.run_api)
QUESTION = "When is the launch?"


def _configure(api: Api, **settings: Any) -> None:
    engine = api.engine
    api.app.state.engine = replace(engine, settings=replace(engine.settings, **settings))


@pytest.fixture
def api(plain_api: Api) -> Iterator[Api]:
    _configure(plain_api, cache_ttl_seconds=3600)
    yield plain_api


@pytest.fixture
def library(api: Api) -> Library:
    library = api.library()
    api.ready_document(library, source_id="plan", metadata=json.dumps({"team": "a"}))
    return library


def _post(api: Api, library: Library, path: str = "/v1/answers", **body: object) -> Any:
    headers = body.pop("headers", library.reader)
    response = api.client.post(path, headers=headers, json={"question": QUESTION, **body})
    assert response.status_code == 200, response.text
    return response


def _entries(api: Api) -> int:
    return len(api.sql("SELECT 1 FROM response_cache"))


def test_the_same_question_is_answered_once(api: Api, library: Library) -> None:
    first = _post(api, library).json()
    again = _post(api, library, question=f"  {QUESTION.replace(' ', '  ')} ").json()

    assert first["cached"] is None
    assert again == {**first, "cached": "exact"}
    assert (api.models.chat_calls, api.models.planning_calls) == (1, 1)


def test_a_stored_answer_streams_and_a_streamed_answer_is_stored(
    api: Api, library: Library
) -> None:
    new = _events(_post(api, library, stream=True).text)
    stored = _events(_post(api, library, stream=True).text)

    assert api.models.chat_calls == 1
    assert [name for name, _ in stored] == ["retrieval", "citations", "delta", "done"]
    assert stored[0][1]["cached"] == "exact"
    assert _text(stored) == _text(new)
    assert stored[1] == new[1] and stored[-1] == new[-1]
    assert _post(api, library).json()["cached"] == "exact"


def _events(text: str) -> list[tuple[str, Any]]:
    blocks = [block.splitlines() for block in text.strip().split("\n\n")]
    return [(name[7:], json.loads(data[6:])) for name, data in blocks]


def _text(events: list[tuple[str, Any]]) -> str:
    return "".join(data["text"] for name, data in events if name == "delta")


def test_searches_are_stored_apart_from_answers(api: Api, library: Library) -> None:
    first = _post(api, library, "/v1/search").json()
    assert _post(api, library, "/v1/search").json() == {**first, "cached": "exact"}
    assert _post(api, library).json()["cached"] is None


def test_fresh_does_the_work_again_and_updates_the_stored_answer(
    api: Api, library: Library
) -> None:
    _post(api, library)
    assert _post(api, library, fresh=True).json()["cached"] is None
    assert api.models.chat_calls == 2
    assert _entries(api) == 1


@pytest.mark.parametrize("difference", [{"limit": 3}, {"filter": {"metadata": {"team": "a"}}}])
def test_another_scope_is_another_answer(
    api: Api, library: Library, difference: dict[str, Any]
) -> None:
    _post(api, library)
    assert _post(api, library, **difference).json()["cached"] is None


def test_another_model_is_another_answer(
    api: Api, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    _post(api, library)
    monkeypatch.setenv("MARGIN_CHAT_MODEL", "another")
    assert _post(api, library).json()["cached"] is None


def test_nothing_crosses_libraries_or_access_groups(api: Api, library: Library) -> None:
    finance = api.key(library, "library", "finance", can_write=True)
    api.upload(finance, content=b"The launch bonus is secret.", access="finance")
    api.drain()
    other = api.library()
    api.ready_document(other)

    seen = _post(api, library, headers=finance).json()
    assert len(seen["citations"]) == 2
    for reader in (library.reader, other.reader):
        body = _post(api, library, headers=reader).json()
        assert body["cached"] is None
        assert len(body["citations"]) == 1


@pytest.mark.parametrize("change", ["add", "replace", "metadata", "delete"])
def test_any_change_to_the_library_forgets_its_answers_only(
    api: Api, library: Library, change: str
) -> None:
    other = api.library()
    api.ready_document(other)
    _post(api, other)
    _post(api, library)
    [document] = api.client.get("/v1/documents", headers=library.reader).json()["items"]

    if change == "add":
        api.ready_document(library, content=b"The launch moved to June.")
    elif change == "replace":
        api.ready_document(library, content=b"The launch moved to June.", source_id="plan")
    elif change == "metadata":
        api.upload(library.writer, source_id="plan", metadata='{"team": "b"}')
    else:
        api.client.delete(f"/v1/documents/{document['id']}", headers=library.writer)

    rows = api.sql("SELECT library_id FROM response_cache")
    assert [row["library_id"] for row in rows] == [other.library_id]
    assert _post(api, library).json()["cached"] is None
    assert _post(api, other).json()["cached"] == "exact"


def test_an_answer_from_before_a_change_is_never_stored(
    api: Api, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document goes away while its answer is being written."""
    save = response_cache.save

    async def delete_first(pool: Any, *args: Any, **kwargs: Any) -> bool:
        await pool.execute("UPDATE documents SET deleted_at = now()")
        return await save(pool, *args, **kwargs)

    monkeypatch.setattr(response_cache, "save", delete_first)
    _post(api, library)
    assert _entries(api) == 0


@pytest.mark.parametrize("trouble", ["embedding", "planning", "citation", "refusal"])
def test_makeshift_or_doubtful_answers_are_not_kept(
    api: Api, library: Library, trouble: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if trouble == "embedding":
        api.models.embedding_status = 503
    elif trouble == "planning":
        api.models.planning_status = 503
    else:
        text = "In May [7]." if trouble == "citation" else "I cannot determine the answer."
        monkeypatch.setattr(api_support, "ANSWER_PARTS", (text, ""))
    body = _post(api, library).json()
    assert _entries(api) == 0
    assert body["invalid_citations"] == ([7] if trouble == "citation" else [])
    assert body["answered"] is (trouble != "refusal")


def test_expired_and_surplus_entries_go(api: Api, library: Library) -> None:
    _configure(api, cache_max_entries=2)
    for number in range(4):
        _post(api, library, question=f"Launch {number}?")
    assert _entries(api) == 2

    api.sql("UPDATE response_cache SET expires_at = now()")
    assert _post(api, library, question="Launch 3?").json()["cached"] is None
    api.call(response_cache.delete_expired, api.engine.pool)
    assert _entries(api) == 1


def test_a_lifetime_of_zero_switches_it_off(api: Api, library: Library) -> None:
    _configure(api, cache_ttl_seconds=0)
    _post(api, library)
    assert _post(api, library).json()["cached"] is None
    assert _entries(api) == 0


def test_a_broken_cache_only_makes_answers_slower(
    api: Api, library: Library, caplog: pytest.LogCaptureFixture
) -> None:
    api.sql("ALTER TABLE response_cache RENAME TO response_cache_away")
    try:
        assert _post(api, library).json()["answer"]
        assert "Response cache" in caplog.text
        assert QUESTION not in caplog.text
    finally:
        api.sql("ALTER TABLE response_cache_away RENAME TO response_cache")


def test_similar_questions_share_an_answer_only_when_switched_on(
    api: Api, library: Library
) -> None:
    """The fake model gives every text the same vector, so only the wording rules decide."""
    reworded = "when is the launch then"
    _post(api, library)
    assert _post(api, library, question=reworded).json()["cached"] is None

    _configure(api, similar_cache_threshold=0.95)
    api.sql("DELETE FROM response_cache")
    _post(api, library)
    assert _post(api, library, question=reworded).json()["cached"] == "similar"
    assert _post(api, library, question="When is the launch in 2031?").json()["cached"] is None
    assert _post(api, library, question=reworded, fresh=True).json()["cached"] is None


def test_similar_questions_stay_within_their_access_group(api: Api, library: Library) -> None:
    _configure(api, similar_cache_threshold=0.95)
    _post(api, library, headers=api.key(library, "library", "finance"))
    assert _post(api, library, question="when is the launch then").json()["cached"] is None


def test_unexpected_errors_are_not_hidden(api: Api, library: Library) -> None:
    cache = response_caching.ResponseCache(
        api.engine.pool,
        response_caching.CachePolicy(60, 10, None),
        lambda _: None,  # type: ignore[arg-type, return-value]
    )
    with pytest.raises(AttributeError):
        api.call(cache.find, "answer", None, QUESTION, {})
