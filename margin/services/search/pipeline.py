"""Coordinate candidate search, fusion and reranking without storage details."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

from margin.services.providers import embed_texts
from margin.services.records import Candidate
from margin.services.search.config import RetrievalConfig
from margin.services.search.fusion import reciprocal_rank_fusion
from margin.services.search.index import SearchIndex
from margin.services.search.reranking import rerank_candidates


@dataclass
class SearchResult:
    items: list[Candidate]
    reranked: bool | None
    timings_ms: dict[str, float]


@contextmanager
def _time_stage(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        timings[stage] = (perf_counter() - started) * 1000


async def _dense_candidates(
    question: str,
    limit: int,
    document_id: str | None,
    index: SearchIndex,
    query_vector: list[float] | None,
    timings: dict[str, float],
) -> list[Candidate]:
    if query_vector is None:
        with _time_stage(timings, "embedding"):
            query_vector = (await embed_texts([question], kind="query"))[0]
    with _time_stage(timings, "dense"):
        return index.dense_search(query_vector, limit, document_id)


async def _find_candidates(
    question: str,
    document_id: str | None,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vector: list[float] | None,
    timings: dict[str, float],
) -> list[Candidate]:
    count = index.count()
    if count == 0:
        return []
    limit = min(config.candidate_k, count)
    dense: list[Candidate] = []
    if config.dense:
        dense = await _dense_candidates(question, limit, document_id, index, query_vector, timings)
        # The baseline returns early on dense misses, even when keyword search is on.
        if not dense:
            return []
    keyword: list[Candidate] = []
    if config.keyword:
        with _time_stage(timings, "keyword"):
            keyword = index.keyword_search(question, limit, document_id)
    with _time_stage(timings, "fusion"):
        return reciprocal_rank_fusion(dense, keyword, top_n=limit) or dense


async def search(
    question: str,
    k: int,
    document_id: str | None,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vector: list[float] | None = None,
) -> SearchResult:
    started = perf_counter()
    timings = {stage: 0.0 for stage in ("embedding", "dense", "keyword", "fusion", "rerank")}
    candidates = await _find_candidates(question, document_id, config, index, query_vector, timings)
    if config.rerank and len(candidates) > 1:
        with _time_stage(timings, "rerank"):
            items, reranked = rerank_candidates(
                question, candidates, k, config.rerank, config.chunking
            )
    else:
        items, reranked = candidates[:k], None
    timings["total"] = (perf_counter() - started) * 1000
    return SearchResult(items, reranked, timings)
