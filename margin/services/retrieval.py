"""Application entry point for the search pipeline."""

from dataclasses import replace
from time import perf_counter

from margin.services.generation import get_prompt_token_budget, prompt_fits_budget
from margin.services.planning import plan_searches
from margin.services.records import DEFAULT_PASSAGES, Candidate
from margin.services.search import (
    ChromaBm25Index,
    RetrievalConfig,
    SearchIndex,
    SearchResult,
    expand_matches,
    search,
    search_in_steps,
)
from margin.services.vector_store import get_chroma_collection


async def _plan_if_enabled(
    question: str, config: RetrievalConfig, index: SearchIndex
) -> tuple[list[str], float]:
    if not config.steps or index.count() == 0:
        return [], 0.0
    started = perf_counter()
    queries = await plan_searches(question)
    return queries, (perf_counter() - started) * 1000


async def _run_search(
    question: str,
    queries: list[str],
    search_k: int,
    document_id: str | None,
    config: RetrievalConfig,
    index: SearchIndex,
) -> SearchResult:
    if config.steps and queries:
        return await search_in_steps(question, queries, search_k, document_id, config, index)
    return await search(question, search_k, document_id, config, index)


async def retrieve(
    question: str,
    k: int = DEFAULT_PASSAGES,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> SearchResult:
    """Return evidence together with retrieval status and timings."""
    config = replace(RetrievalConfig.app_default(), rerank=use_reranker)
    index = ChromaBm25Index(get_chroma_collection(), tokenizer=config.tokenizer)
    search_k = config.candidate_k if config.expand else k

    queries, planning_ms = await _plan_if_enabled(question, config, index)
    result = await _run_search(question, queries, search_k, document_id, config, index)
    if config.steps:
        result.timings_ms["planning"] = planning_ms
        result.timings_ms["total"] = result.timings_ms.get("total", 0.0) + planning_ms

    if not config.expand:
        return result
    budget = get_prompt_token_budget()
    expanded = expand_matches(
        result.items,
        index,
        fits=lambda sources: prompt_fits_budget(question, sources, budget),
        max_matches=k,
    )
    return SearchResult(expanded, result.reranked, result.timings_ms)


async def retrieve_context(
    question: str,
    k: int = DEFAULT_PASSAGES,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    """Keep the existing list-returning entry point for evidence-only callers."""
    return (await retrieve(question, k, document_id, use_reranker)).items
