"""Application entry point for the baseline search pipeline."""

from dataclasses import replace

from margin.services.records import Candidate
from margin.services.search import ChromaBm25Index, RetrievalConfig, search
from margin.services.vector_store import get_chroma_collection


async def retrieve_context(
    question: str,
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[Candidate]:
    config = replace(RetrievalConfig.baseline(), rerank=use_reranker)
    index = ChromaBm25Index(get_chroma_collection(), tokenizer=config.tokenizer)
    return (await search(question, k, document_id, config, index)).items
