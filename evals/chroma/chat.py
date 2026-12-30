"""One cited answer from the Chroma collection, for the live benchmark."""

from __future__ import annotations

from pydantic import BaseModel

from evals.chroma.app import scope_and_index_for_document
from margin.services.generation import generate_grounded_answer
from margin.services.records import CitationReference
from margin.services.retrieval import retrieve
from margin.services.search import RetrievalConfig


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationReference]


async def chat(question: str, k: int, document_id: str) -> ChatResponse:
    scope, index = scope_and_index_for_document(
        document_id, RetrievalConfig.app_default().tokenizer
    )
    result = await retrieve(question, scope, index, k=k)
    answer, citations = await generate_grounded_answer(question, result.items)
    return ChatResponse(answer=answer, citations=citations)
