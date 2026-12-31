import asyncio
from uuid import UUID

import pytest

from evals.records import Document
from evals.search.library import DatasetIndex, open_library
from evals.search.remembering import OFFLINE_SCOPE
from evals.search.store import MemoryStore
from margin.scope import SearchScope


async def _embed(texts: list[str]) -> list[list[float]]:
    return [[float("amber" in text), float("birch" in text)] for text in texts]


def _store() -> MemoryStore:
    store = MemoryStore(_embed)
    for number, word in enumerate(("amber", "birch"), start=1):
        document = Document(str(UUID(int=number)), "wiki", f"{word}.txt", word)
        pages = [{"text": f"{word} one", "page": 1}, {"text": f"{word} two", "page": 1}]
        asyncio.run(store.add(document, pages))
    return store


def test_both_searches_find_the_right_passages() -> None:
    index = asyncio.run(_store().finish(4))
    dense = asyncio.run(index.dense_search(OFFLINE_SCOPE, [0.0, 1.0], 2))
    keyword = asyncio.run(index.keyword_search(OFFLINE_SCOPE, "Birch two", 1))
    assert [item["text"] for item in dense] == ["birch one", "birch two"]
    assert [item["text"] for item in keyword] == ["birch two"]
    assert asyncio.run(index.keyword_search(OFFLINE_SCOPE, "??? _", 5)) == []


def test_only_selected_documents_are_searched() -> None:
    index = asyncio.run(_store().finish(4))
    scope = SearchScope(library=OFFLINE_SCOPE.library, document_ids=(UUID(int=1),))
    assert {item["document"] for item in asyncio.run(index.dense_search(scope, [0.0, 1.0], 9))} == {
        "amber.txt"
    }
    assert asyncio.run(index.keyword_search(scope, "birch", 9)) == []


def test_an_incomplete_index_is_refused() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        asyncio.run(_store().finish(5))


def test_results_carry_dataset_ids_and_keep_the_version_id() -> None:
    index = asyncio.run(_store().finish(4))
    named = DatasetIndex(index, {str(UUID(int=1)): "dsid_amber", str(UUID(int=2)): "dsid_birch"})
    for items in (
        asyncio.run(named.dense_search(OFFLINE_SCOPE, [1.0, 0.0], 1)),
        asyncio.run(named.keyword_search(OFFLINE_SCOPE, "amber", 1)),
        asyncio.run(named.document_chunks(OFFLINE_SCOPE, str(UUID(int=1)))),
    ):
        assert items[0]["document_id"] == "dsid_amber"
        assert items[0]["version_id"] == str(UUID(int=1))


def test_a_real_run_names_the_missing_setting(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MARGIN_EVAL_DATABASE_URL", raising=False)

    async def open_it() -> None:
        async with open_library({}, tmp_path, _embed):
            pass

    with pytest.raises(ValueError, match="MARGIN_EVAL_DATABASE_URL is required"):
        asyncio.run(open_it())
