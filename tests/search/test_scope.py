import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest

from margin.scope import LibraryScope, SearchScope
from margin.services.retrieval import retrieve
from margin.services.search import RetrievalConfig, expand_matches, search, search_in_steps
from tests.search.fakes import FakeSearchIndex, StoredPassage


def test_empty_document_filter_is_an_error() -> None:
    library = LibraryScope(library_id=uuid4())
    with pytest.raises(ValueError):
        SearchScope(library=library, document_ids=())


def test_every_index_call_receives_the_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    library = LibraryScope(library_id=uuid4())
    doc_id = uuid4()
    scope = SearchScope(library=library, document_ids=(doc_id,))

    index = FakeSearchIndex(
        [
            StoredPassage(
                library_id=library.library_id,
                access=("library",),
                document_id=str(doc_id),
                version_id="ver-1",
                source_url=None,
                filename="report.pdf",
                page=1,
                chunk_id=0,
                text="alpha beta gamma",
                embedding=[1.0, 0.0],
            ),
            StoredPassage(
                library_id=library.library_id,
                access=("library",),
                document_id=str(doc_id),
                version_id="ver-1",
                source_url=None,
                filename="report.pdf",
                page=1,
                chunk_id=1,
                text="neighbouring context",
                embedding=[0.5, 0.5],
            ),
        ]
    )
    config = replace(RetrievalConfig.baseline(), rerank=False)

    asyncio.run(search("alpha", 5, scope, config, index, query_vector=[1.0, 0.0]))
    asyncio.run(
        search_in_steps(
            "alpha",
            ["beta"],
            5,
            scope,
            config,
            index,
            query_vectors={"alpha": [1.0, 0.0], "beta": [1.0, 0.0]},
        )
    )
    seed = asyncio.run(index.dense_search(scope, [1.0, 0.0], 1))
    asyncio.run(expand_matches(seed, scope, index, fits=lambda _s: True))

    assert index.calls
    assert all(call_scope == scope for _, call_scope in index.calls)
    methods = {method for method, _ in index.calls}
    assert {"has_passages", "dense_search", "keyword_search", "document_chunks"} <= methods

    index.calls.clear()

    async def fake_plan(question: str) -> list[str]:
        del question
        return []

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        del kind
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("margin.services.retrieval.plan_searches", fake_plan)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)
    asyncio.run(retrieve("alpha", scope, index, k=2, use_reranker=False))
    assert index.calls
    assert all(call_scope == scope for _, call_scope in index.calls)
