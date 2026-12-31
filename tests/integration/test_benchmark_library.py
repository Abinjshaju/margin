"""The benchmark library is filled by the engine's own import and never filled twice."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.records import Document
from evals.search import library
from evals.search.library import open_library

DOCUMENTS = [
    (Document("dsid_a", "wiki", "A title / with a slash", "amber project"), ["amber", "more"]),
    (Document("dsid_b", "slack", "B title", "birch\x00 project"), ["birch\x00 project"]),
]


async def _embed(texts: list[str]) -> list[list[float]]:
    return [[1.0 if "amber" in text else 0.0, 1.0] + [0.0] * 766 for text in texts]


@pytest.fixture(autouse=True)
def eval_databases(monkeypatch, db_pool, test_database_url, test_qdrant_prefix, qdrant_url) -> None:
    del db_pool  # it empties the tables that earlier tests filled
    monkeypatch.setenv("MARGIN_EVAL_DATABASE_URL", test_database_url)
    monkeypatch.setenv("MARGIN_EVAL_QDRANT_URL", qdrant_url)
    monkeypatch.setattr(library, "ALIAS_NAME", f"{test_qdrant_prefix}benchmark")


async def _fill(tmp_path: Path, identity: dict[str, object], embed, count: int = 3):
    async with open_library(identity, tmp_path, embed) as store:
        for document, texts in DOCUMENTS:
            await store.add(document, [{"text": text, "page": 1} for text in texts])
        index = await store.finish(count)
        return await index.dense_search(store.scope, [1.0, 0.0] + [0.0] * 766, 3)


@pytest.mark.asyncio
async def test_documents_are_searchable_by_dataset_id_and_not_embedded_twice(tmp_path) -> None:
    found = await _fill(tmp_path, {"sample": "one"}, _embed)
    assert [found[0]["document_id"], found[0]["document"], found[0]["text"]] == [
        "dsid_a",
        "A title / with a slash",
        "amber",
    ]
    assert {item["document_id"] for item in found} == {"dsid_a", "dsid_b"}

    async def refuse(texts: list[str]) -> list[list[float]]:
        raise AssertionError(f"embedded again: {texts}")

    assert await _fill(tmp_path, {"sample": "one"}, refuse) == found


@pytest.mark.asyncio
async def test_a_missing_passage_is_reported_instead_of_scored(tmp_path) -> None:
    with pytest.raises(ValueError, match="incomplete: 4 passages expected, 3 stored"):
        await _fill(tmp_path, {"sample": "two"}, _embed, count=4)


@pytest.mark.asyncio
async def test_an_embedding_error_stops_the_run_with_its_own_message(tmp_path) -> None:
    async def broken(texts: list[str]) -> list[list[float]]:
        del texts
        raise RuntimeError("model is away")

    with pytest.raises(RuntimeError, match="model is away"):
        await _fill(tmp_path, {"sample": "three"}, broken)
