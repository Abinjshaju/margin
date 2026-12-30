"""Retrieval over the Chroma collection."""

from dataclasses import replace
from uuid import UUID

from evals.chroma.store import get_chroma_collection
from margin.scope import LibraryScope, SearchScope
from margin.services.records import DEFAULT_PASSAGES, Candidate
from margin.services.retrieval import retrieve
from margin.services.search import ChromaBm25Index, RetrievalConfig
from margin.services.search.config import TokenizerMode

DEFAULT_LIBRARY_SCOPE = LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000"))


def scope_and_index_for_document(
    document_id: str | None, tokenizer: TokenizerMode
) -> tuple[SearchScope, ChromaBm25Index]:
    """Build a SearchScope and ChromaBm25Index for one document or everything."""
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


async def retrieve_context(
    question: str,
    k: int = DEFAULT_PASSAGES,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    """Keep the list-returning entry point for evidence-only callers."""
    config = replace(RetrievalConfig.app_default(), rerank=use_reranker)
    scope, index = scope_and_index_for_document(document_id, config.tokenizer)
    return (await retrieve(question, scope, index, k=k, use_reranker=use_reranker)).items
