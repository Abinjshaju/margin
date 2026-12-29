"""Application entry point for the search pipeline."""

from dataclasses import replace

from margin.services.generation import get_prompt_token_budget, prompt_fits_budget
from margin.services.records import Candidate
from margin.services.search import (
    ChromaBm25Index,
    RetrievalConfig,
    SearchResult,
    expand_matches,
    search,
)
from margin.services.vector_store import get_chroma_collection


async def retrieve(
    question: str,
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> SearchResult:
    """Return evidence together with retrieval status and timings."""
    config = replace(RetrievalConfig.app_default(), rerank=use_reranker)
    index = ChromaBm25Index(get_chroma_collection(), tokenizer=config.tokenizer)
    search_k = config.candidate_k if config.expand else k
    result = await search(question, search_k, document_id, config, index)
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
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    """Keep the existing list-returning entry point for evidence-only callers."""
    return (await retrieve(question, k, document_id, use_reranker)).items
