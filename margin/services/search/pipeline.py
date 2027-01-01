"""Coordinate candidate search, fusion and reranking without storage details."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

from margin.scope import SearchScope
from margin.services.providers import ModelUnavailable, embed_texts, get_model_name
from margin.services.query_vectors import remembered
from margin.services.records import Candidate
from margin.services.search.config import RetrievalConfig
from margin.services.search.fusion import reciprocal_rank_fusion
from margin.services.search.index import SearchIndex
from margin.services.search.reranking import rerank_candidates

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    items: list[Candidate]
    reranked: bool | None
    timings_ms: dict[str, float]
    # The embedding model was down, so only passages sharing words with the question were found.
    keyword_only: bool = False
    # Whether the plan for the search worked; None when no planning was asked for.
    planned: bool | None = None

    @property
    def degraded(self) -> bool:
        """Whether a step was skipped because of a failure, so a later try may find more."""
        return self.keyword_only or self.reranked is False or self.planned is False


@contextmanager
def _time_stage(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        timings[stage] = (perf_counter() - started) * 1000


async def embed_question(question: str) -> list[float]:
    """The question's vector, from memory if it was asked before."""
    model = f"{os.getenv('MARGIN_EMBEDDING_BASE_URL')} {get_model_name('embedding')}"
    vector = remembered.get(model, question)
    if vector is None:
        vector = (await embed_texts([question], kind="query"))[0]
        remembered.put(model, question, vector)
    return vector


async def _dense_candidates(
    question: str,
    limit: int,
    scope: SearchScope,
    index: SearchIndex,
    query_vector: list[float] | None,
    timings: dict[str, float],
) -> list[Candidate]:
    if query_vector is None:
        with _time_stage(timings, "embedding"):
            query_vector = await embed_question(question)
    with _time_stage(timings, "dense"):
        return await index.dense_search(scope, query_vector, limit)


async def _find_candidates(
    question: str,
    scope: SearchScope,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vector: list[float] | None,
    timings: dict[str, float],
) -> tuple[list[Candidate], bool]:
    """Return the candidates, and whether keyword search had to do without the other one."""
    if not await index.has_passages(scope):
        return [], False
    limit = config.candidate_k
    dense: list[Candidate] = []
    keyword_only = False
    if config.dense:
        try:
            dense = await _dense_candidates(question, limit, scope, index, query_vector, timings)
        except ModelUnavailable as exc:
            if not config.keyword:
                raise
            logger.warning("Searching by keyword only: %s", exc)
            keyword_only = True
        # The baseline returns early on dense misses, even when keyword search is on.
        if not dense and not keyword_only:
            return [], False
    keyword: list[Candidate] = []
    if config.keyword:
        with _time_stage(timings, "keyword"):
            keyword = await index.keyword_search(scope, question, limit)
    with _time_stage(timings, "fusion"):
        return reciprocal_rank_fusion(dense, keyword, top_n=limit) or dense, keyword_only


async def search(
    question: str,
    k: int,
    scope: SearchScope,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vector: list[float] | None = None,
) -> SearchResult:
    started = perf_counter()
    timings = {stage: 0.0 for stage in ("embedding", "dense", "keyword", "fusion", "rerank")}
    candidates, keyword_only = await _find_candidates(
        question, scope, config, index, query_vector, timings
    )
    if config.rerank and len(candidates) > 1:
        with _time_stage(timings, "rerank"):
            items, reranked = await rerank_candidates(
                question, candidates, k, config.rerank, config.chunking
            )
    else:
        items, reranked = candidates[:k], None
    timings["total"] = (perf_counter() - started) * 1000
    return SearchResult(items, reranked, timings, keyword_only)
