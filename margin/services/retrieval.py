"""Application entry point for the search pipeline."""

from dataclasses import replace
from time import perf_counter
from uuid import UUID

from margin.scope import LibraryScope, SearchScope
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
from margin.services.search.config import TokenizerMode
from margin.services.vector_store import get_chroma_collection

DEFAULT_LIBRARY_SCOPE = LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000"))


def scope_and_index_for_document(
    document_id: str | None, tokenizer: TokenizerMode
) -> tuple[SearchScope, ChromaBm25Index]:
    """Build a SearchScope and ChromaBm25Index for HTTP routes and legacy callers."""
    collection = get_chroma_collection()
    if not document_id:
        return (
            SearchScope(library=DEFAULT_LIBRARY_SCOPE),
            ChromaBm25Index(collection, tokenizer=tokenizer),
        )
    try:
        doc_uuid = UUID(document_id)
    except ValueError:
        return (
            SearchScope(library=DEFAULT_LIBRARY_SCOPE),
            ChromaBm25Index(collection, tokenizer=tokenizer, document_id=document_id),
        )
    return (
        SearchScope(library=DEFAULT_LIBRARY_SCOPE, document_ids=(doc_uuid,)),
        ChromaBm25Index(collection, tokenizer=tokenizer),
    )


async def _plan_if_enabled(
    question: str, scope: SearchScope, config: RetrievalConfig, index: SearchIndex
) -> tuple[list[str], float]:
    if not config.steps or not await index.has_passages(scope):
        return [], 0.0
    started = perf_counter()
    queries = await plan_searches(question)
    return queries, (perf_counter() - started) * 1000


async def _run_search(
    question: str,
    queries: list[str],
    search_k: int,
    scope: SearchScope,
    config: RetrievalConfig,
    index: SearchIndex,
) -> SearchResult:
    if config.steps and queries:
        return await search_in_steps(question, queries, search_k, scope, config, index)
    return await search(question, search_k, scope, config, index)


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
    return SearchResult(expanded, result.reranked, result.timings_ms)


async def retrieve_context(
    question: str,
    k: int = DEFAULT_PASSAGES,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    """Keep the existing list-returning entry point for evidence-only callers."""
    config = replace(RetrievalConfig.app_default(), rerank=use_reranker)
    scope, index = scope_and_index_for_document(document_id, config.tokenizer)
    return (await retrieve(question, scope, index, k=k, use_reranker=use_reranker)).items
