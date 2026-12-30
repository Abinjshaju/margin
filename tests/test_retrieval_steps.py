import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

import chromadb
import pytest

from evals.chroma import app as chroma_app
from evals.chroma import ingestion
from margin.scope import LibraryScope, SearchScope
from margin.services import retrieval
from margin.services.search import (
    ChromaBm25Index,
    RetrievalConfig,
    SearchIndex,
    SearchResult,
    bm25_cache,
    pipeline,
    reranking,
    search,
)
from margin.services.search import index as index_module
from margin.services.search.fusion import reciprocal_rank_fusion
from tests.fixtures.make_retrieval_golden import FakeCollection, FakeRanker, record_cases

GOLDEN = Path(__file__).with_name("fixtures") / "retrieval_golden.json"


_SCOPE = SearchScope(library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000")))


def item(chunk_id, score=0.8, document_id="doc-1"):
    return {
        "text": f"Evidence {chunk_id}",
        "document": "report.pdf",
        "document_id": document_id,
        "version_id": document_id,
        "source_url": None,
        "page": 2,
        "chunk_id": chunk_id,
        "score": score,
    }


def fake_index(dense=None, keyword=None, has_passages=True):
    return SimpleNamespace(
        has_passages=AsyncMock(return_value=has_passages),
        dense_search=AsyncMock(return_value=dense or []),
        keyword_search=AsyncMock(return_value=keyword or []),
    )


def run_search(index, config=None, query_vector=None):
    return asyncio.run(
        search("question", 5, _SCOPE, config or RetrievalConfig.baseline(), index, query_vector)
    )


def test_baseline_config_is_frozen_and_exact():
    config = RetrievalConfig.baseline()
    assert (
        config.keyword,
        config.dense,
        config.rerank,
        config.candidate_k,
        config.chunking,
        config.tokenizer,
    ) == (True, True, True, 25, "chars-4000", "whitespace")
    with pytest.raises(FrozenInstanceError):
        config.dense = False


@pytest.mark.parametrize("field,value", [("chunking", "semantic"), ("tokenizer", "unicode")])
def test_nonbaseline_chunking_and_tokenizer_are_rejected(field, value):
    with pytest.raises(ValueError):
        replace(RetrievalConfig.baseline(), **{field: value})


def test_index_rejects_unimplemented_tokenizer():
    with pytest.raises(ValueError):
        ChromaBm25Index(FakeCollection(), tokenizer="unicode")


def test_baseline_matches_pre_refactor_golden_including_order_and_scores():
    expected = json.loads(GOLDEN.read_text())
    assert len(expected) == 24
    actual = asyncio.run(record_cases(RetrievalConfig.baseline()))
    for case in actual:
        for row in case["items"]:
            assert row.pop("version_id") == row["document_id"]
            assert row.pop("source_url") is None
    assert actual == expected


def test_keyword_only_never_embeds_or_runs_dense_search(monkeypatch):
    embed = AsyncMock(side_effect=AssertionError("keyword search must not embed"))
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    index = fake_index(keyword=[item(1)])
    result = run_search(index, replace(RetrievalConfig.baseline(), dense=False))
    assert [row["chunk_id"] for row in result.items] == [1]
    embed.assert_not_awaited()
    index.dense_search.assert_not_called()
    index.keyword_search.assert_called_once_with(_SCOPE, "question", 25)


def test_meaning_only_never_calls_keyword_search(monkeypatch):
    embed = AsyncMock(return_value=[[0.1, 0.2]])
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    index = fake_index(dense=[item(1)])
    result = run_search(index, replace(RetrievalConfig.baseline(), keyword=False))
    assert len(result.items) == 1
    embed.assert_awaited_once_with(["question"], kind="query")
    index.dense_search.assert_called_once_with(_SCOPE, [0.1, 0.2], 25)
    index.keyword_search.assert_not_called()


def test_precomputed_vector_skips_embedding(monkeypatch):
    embed = AsyncMock(side_effect=AssertionError("vector was provided"))
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    index = fake_index(dense=[item(1)])
    run_search(index, query_vector=[0.3, 0.7])
    embed.assert_not_awaited()
    index.dense_search.assert_called_once_with(_SCOPE, [0.3, 0.7], 25)


def test_fusion_rewards_overlap_and_deduplicates():
    shared = item(0)
    dense = [item(1), shared]
    keyword = [item(2), dict(shared)]
    results = reciprocal_rank_fusion(dense, keyword)
    assert [row["chunk_id"] for row in results] == [0, 1, 2]
    assert results[0]["rrf_score"] == 2 / 62
    assert results[0]["rrf_score"] > results[1]["rrf_score"]
    assert "rrf_score" not in shared


@pytest.mark.parametrize(
    "rerank,count,expected", [(True, 2, True), (False, 2, None), (True, 1, None)]
)
def test_reranked_status_and_timings(monkeypatch, rerank, count, expected):
    ranker = Mock(wraps=FakeRanker())
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: ranker)
    index = fake_index(dense=[item(i) for i in range(count)])
    result = run_search(index, replace(RetrievalConfig.baseline(), rerank=rerank), [0.1])
    assert isinstance(result, SearchResult)
    assert result.reranked is expected
    assert result.timings_ms and all(
        isinstance(ms, float) and ms >= 0 for ms in result.timings_ms.values()
    )
    assert "total" in result.timings_ms
    assert ranker.rerank.call_count == (1 if expected else 0)


def test_reranker_failure_keeps_fused_order_and_reports_false(monkeypatch):
    index = fake_index(dense=[item(2), item(1)])
    monkeypatch.setattr(
        reranking, "get_flashrank_ranker", Mock(side_effect=RuntimeError("unavailable"))
    )
    result = run_search(index, query_vector=[0.1])
    assert result.reranked is False
    assert result.items == reciprocal_rank_fusion([item(2), item(1)], [])


def test_empty_index_never_embeds_or_queries(monkeypatch):
    embed = AsyncMock(side_effect=AssertionError("empty library"))
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    index = fake_index(has_passages=False)
    result = run_search(index)
    assert result.items == [] and result.reranked is None
    embed.assert_not_awaited()
    index.dense_search.assert_not_called()
    index.keyword_search.assert_not_called()


def test_empty_dense_results_preserve_baseline_early_return():
    index = fake_index(keyword=[item(1)])
    assert run_search(index, query_vector=[0.1]).items == []
    index.keyword_search.assert_not_called()


def test_configured_candidate_limit_reaches_both_searches():
    index = fake_index(dense=[item(1)])
    config = replace(RetrievalConfig.baseline(), candidate_k=7)
    run_search(index, config, [0.1])
    index.dense_search.assert_called_once_with(_SCOPE, [0.1], 7)
    index.keyword_search.assert_called_once_with(_SCOPE, "question", 7)


def test_public_wrapper_maps_reranker_flag_and_returns_only_items(monkeypatch):
    import inspect

    assert list(inspect.signature(chroma_app.retrieve_context).parameters) == [
        "question",
        "k",
        "document_id",
        "use_reranker",
    ]
    collection = FakeCollection()
    monkeypatch.setattr(chroma_app, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls.baseline()),
    )
    search_mock = AsyncMock(return_value=SearchResult([item(1)], None, {}))
    monkeypatch.setattr(retrieval, "search", search_mock)
    result = asyncio.run(chroma_app.retrieve_context("question", use_reranker=False))
    assert result == [item(1)]
    arguments = search_mock.call_args
    config = arguments.kwargs.get("config") or arguments.args[3]
    assert config == replace(RetrievalConfig.app_default(), rerank=False)


def test_index_add_delete_and_count_preserve_document_metadata():
    collection = Mock()
    collection.count.return_value = 2
    index: SearchIndex = ChromaBm25Index(collection, tokenizer="whitespace")
    chunks = [
        {"text": "One", "document_id": "doc-1", "filename": "report.pdf", "page": 7, "chunk_id": 0},
        {"text": "Two", "document_id": "doc-1", "filename": "report.pdf", "page": 8, "chunk_id": 1},
    ]
    index.add(chunks, [[0.1], [0.2]])
    collection.add.assert_called_once_with(
        ids=["doc-1-0", "doc-1-1"],
        documents=["One", "Two"],
        embeddings=[[0.1], [0.2]],
        metadatas=[
            {key: value for key, value in chunk.items() if key != "text"} for chunk in chunks
        ],
    )
    assert index.count() == 2
    index.delete("doc-1")
    collection.delete.assert_called_once_with(where={"document_id": "doc-1"})


@pytest.mark.parametrize(
    "space,distance,score",
    [("cosine", 0.2, 0.8), ("ip", 0.2, 0.6), ("l2", 0.2, 0.9), ("cosine", 3, 0.0)],
)
def test_dense_index_preserves_distance_conversion_and_page_fallback(space, distance, score):
    collection = Mock(metadata={"hnsw:space": space})
    collection.count.return_value = 10
    collection.query.return_value = {
        "documents": [["Evidence"]],
        "metadatas": [[{}]],
        "distances": [[distance]],
    }
    index = ChromaBm25Index(collection, tokenizer="whitespace", document_id="doc-1")
    rows = asyncio.run(index.dense_search(_SCOPE, [0.1], 5))
    assert rows[0]["score"] == score and rows[0]["page"] == 1
    collection.query.assert_called_once_with(
        query_embeddings=[[0.1]],
        n_results=5,
        include=["documents", "metadatas", "distances"],
        where={"document_id": "doc-1"},
    )


def test_keyword_index_filters_document_and_reuses_bm25(monkeypatch):
    collection = FakeCollection()
    original = index_module.BM25Okapi
    factory = Mock(wraps=original)
    monkeypatch.setattr(index_module, "BM25Okapi", factory)
    index = ChromaBm25Index(collection, tokenizer="whitespace", document_id="doc-3")
    for _ in range(2):
        rows = asyncio.run(index.keyword_search(_SCOPE, "salinity", 5))
        assert rows and all(row["document_id"] == "doc-3" for row in rows)
        assert all(row["score"] > 0 and row["page"] >= 1 for row in rows)
    assert factory.call_count == 1


def test_ingestion_writes_through_search_index(monkeypatch):
    from io import BytesIO

    from fastapi import UploadFile

    index = Mock()
    factory = Mock(return_value=index)
    monkeypatch.setattr(ingestion, "ChromaBm25Index", factory)
    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: "collection")
    monkeypatch.setattr(
        ingestion, "read_pdf", lambda contents, limits: [{"text": "Evidence", "page": 7}]
    )
    monkeypatch.setattr(ingestion, "embed_texts", AsyncMock(return_value=[[0.1]]))
    result = asyncio.run(
        ingestion.process_document(UploadFile(filename="test.pdf", file=BytesIO(b"%PDF-test")))
    )
    chunks, vectors = index.add.call_args.args
    assert chunks == [
        {
            "text": "Evidence",
            "page": 7,
            "document_id": result.document_id,
            "filename": "test.pdf",
            "chunk_id": 0,
        }
    ]
    assert vectors == [[0.1]] and result.chunks == 1


@pytest.mark.parametrize(
    "page_size, document_id, expected_calls",
    [(2, None, 4), (3, None, 3), (2, "doc-1", 2), (3, "doc-1", 2)],
)
def test_keyword_search_pages_chroma_reads_and_matches_full_bm25(
    tmp_path, monkeypatch, page_size, document_id, expected_calls
):
    client = chromadb.PersistentClient(path=str(tmp_path))
    collection = client.get_or_create_collection(
        name="paged_docs", metadata={"hnsw:space": "cosine"}
    )
    chunks = [
        {
            "text": f"alpha term{i} shared",
            "document_id": f"doc-{i // 3 + 1}",
            "filename": f"file-{i // 3 + 1}.pdf",
            "page": i % 3 + 1,
            "chunk_id": i % 3,
        }
        for i in range(6)
    ]
    chunks[1]["text"] = "beta only"
    chunks[4]["text"] = "gamma only"
    index = ChromaBm25Index(collection, tokenizer="whitespace", document_id=document_id)
    index.add(chunks, [[float(i)] for i in range(6)])

    bm25_cache.clear_bm25_cache()
    monkeypatch.setattr(index_module, "CHROMA_GET_PAGE_SIZE", page_size)
    with patch.object(collection, "get", wraps=collection.get) as get_spy:
        paged = asyncio.run(index.keyword_search(_SCOPE, "alpha", 10))

    assert get_spy.call_count == expected_calls
    assert all(
        call.kwargs.get("limit") is not None and call.kwargs["limit"] <= page_size
        for call in get_spy.call_args_list
    )

    bm25_cache.clear_bm25_cache()
    monkeypatch.setattr(index_module, "CHROMA_GET_PAGE_SIZE", 100)
    with patch.object(collection, "get", wraps=collection.get) as unpaged_spy:
        unpaged = asyncio.run(index.keyword_search(_SCOPE, "alpha", 10))
    assert unpaged_spy.call_count == 1
    assert paged and paged == unpaged
