"""Application entry point for the search pipeline."""

import os
from dataclasses import replace
from time import perf_counter

from margin.scope import SearchScope
from margin.services.generation import get_prompt_token_budget, prompt_fits_budget
from margin.services.planning import plan_searches
from margin.services.records import DEFAULT_PASSAGES
from margin.services.search import (
    RetrievalConfig,
    SearchIndex,
    SearchResult,
    expand_matches,
    search,
    search_in_steps,
)


async def _plan_if_enabled(
    question: str, scope: SearchScope, config: RetrievalConfig, index: SearchIndex
) -> tuple[list[str] | None, float]:
    """Return the planned queries, empty if planning failed and None if there was no need."""
    if not config.steps or not await index.has_passages(scope):
        return None, 0.0
    started = perf_counter()
    queries = await plan_searches(question)
    return queries, (perf_counter() - started) * 1000


async def _run_search(
    question: str,
    queries: list[str] | None,
    search_k: int,
    scope: SearchScope,
    config: RetrievalConfig,
    index: SearchIndex,
) -> SearchResult:
    if config.steps and queries:
        return await search_in_steps(question, queries, search_k, scope, config, index)
    return await search(question, search_k, scope, config, index)


def _minimum_evidence_score() -> float | None:
    """The reranker score the best passage must reach; unset means any passage will do."""
    raw = os.getenv("MARGIN_MIN_EVIDENCE_SCORE")
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("MARGIN_MIN_EVIDENCE_SCORE must be a number from 0 to 1") from exc
    if not 0 <= value <= 1:
        raise ValueError("MARGIN_MIN_EVIDENCE_SCORE must be a number from 0 to 1")
    return value


def _evidence_is_weak(result: SearchResult) -> bool:
    minimum = _minimum_evidence_score()
    # Without reranking, scores are on another scale and say nothing about relevance.
    if minimum is None or not result.reranked or not result.items:
        return False
    return max(item["score"] for item in result.items) < minimum


async def retrieve(
    question: str,
    scope: SearchScope,
    index: SearchIndex,
    k: int = DEFAULT_PASSAGES,
    *,
    use_reranker: bool = True,
) -> SearchResult:
    """Return evidence together with retrieval status and timings."""
    config = replace(RetrievalConfig.app_default(), rerank=use_reranker)
    search_k = config.candidate_k if config.expand else k

    queries, planning_ms = await _plan_if_enabled(question, scope, config, index)
    result = await _run_search(question, queries, search_k, scope, config, index)
    if config.steps:
        result.timings_ms["planning"] = planning_ms
        result.timings_ms["total"] = result.timings_ms.get("total", 0.0) + planning_ms

        result.planned = None if queries is None else bool(queries)
    if _evidence_is_weak(result):
        return replace(result, items=[])

    if not config.expand:
        return result
    budget = get_prompt_token_budget()
    expanded = await expand_matches(
        result.items,
        scope,
        index,
        fits=lambda sources: prompt_fits_budget(question, sources, budget),
        max_matches=k,
    )
    return replace(result, items=expanded)
