import asyncio
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

from evals.search.smoke import FakeRanker
from margin.scope import LibraryScope, SearchScope
from margin.services.search import (
    RetrievalConfig,
    SearchResult,
    pipeline,
    reranking,
    search,
)
from margin.services.search.fusion import reciprocal_rank_fusion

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
    assert ranker.rerank.call_count == (count if expected else 0)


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
