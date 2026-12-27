"""Application entry point for the search pipeline."""

from dataclasses import replace

from margin.services.records import Candidate
from margin.services.search import ChromaBm25Index, RetrievalConfig, SearchResult, search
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
    return await search(question, k, document_id, config, index)


async def retrieve_context(
    question: str,
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    """Keep the existing list-returning entry point for evidence-only callers."""
    return (await retrieve(question, k, document_id, use_reranker)).items
