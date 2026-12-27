import json
import re
from typing import Any, AsyncGenerator

from margin.models.schemas import CitationReference
from openai import AsyncOpenAI

from margin.services.models import get_client, resolve_endpoint


def get_async_openai_client() -> AsyncOpenAI:
    """Compatibility wrapper for the generation chat client."""
    return get_client(resolve_endpoint("chat"))

SYSTEM_PROMPT = (
    "You are a precise, grounded document QA assistant. Answer the user's question using ONLY the provided context.\n\n"
    "Grounding & Synthesis Rules:\n"
    "1. Every factual statement or key piece of information in your answer MUST include an inline citation citing the source number, for example [1] or [1, 2].\n"
    "2. Place citations directly after the sentence or clause they support.\n"
    "3. Synthesize information across narrative text, bullet points, and tables.\n"
    "4. If the context does not contain enough information to answer the question, state: 'I cannot determine the answer from the uploaded documents.'\n"
    "5. Do not make up facts or extrapolate beyond the provided text."
)
NO_CONTEXT_ANSWER = "I couldn't find any relevant context in the uploaded documents to answer your question."
_WORD_PATTERN = re.compile(r"[\w.-]+", re.UNICODE)
_PASSAGE_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_QUESTION_STOPWORDS = {
    "and",
    "are",
    "did",
    "does",
    "for",
    "from",
    "how",
    "the",
    "this",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "with",
}


def _evidence_snippet(text: str, question: str, max_chars: int = 480) -> str:
    """Select the passage in a retrieved chunk that best overlaps the question."""
    passages = [passage.strip() for passage in _PASSAGE_PATTERN.split(text) if passage.strip()]
    if not passages:
        return text[:max_chars].strip()

    question_terms = {
        term.casefold()
        for term in _WORD_PATTERN.findall(question)
        if len(term) >= 3 and term.casefold() not in _QUESTION_STOPWORDS
    }

    def relevance(passage: str) -> tuple[int, int]:
        passage_terms = {term.casefold() for term in _WORD_PATTERN.findall(passage)}
        return len(question_terms & passage_terms), -len(passage)

    best_passage = max(passages, key=relevance)
    if relevance(best_passage)[0] == 0:
        best_passage = passages[0]
    if len(best_passage) <= max_chars:
        return best_passage

    lowered = best_passage.casefold()
    match_positions = [lowered.find(term) for term in question_terms if lowered.find(term) >= 0]
    center = min(match_positions) if match_positions else 0
    start = max(0, min(center - max_chars // 3, len(best_passage) - max_chars))
    snippet = best_passage[start : start + max_chars].strip()
    return f"{'...' if start else ''}{snippet}{'...' if start + max_chars < len(best_passage) else ''}"


def _prepare_grounded_request(
    question: str,
    context: list[dict[str, Any]],
) -> tuple[str, list[CitationReference]]:
    context_blocks: list[str] = []
    citations: list[CitationReference] = []

    for source_id, item in enumerate(context, start=1):
        context_blocks.append(
            f"[Source {source_id}] (File: {item['document']}, Page: {item['page']})\n{item['text']}\n"
        )
        citations.append(
            CitationReference(
                source_id=source_id,
                document=item["document"],
                page=item["page"],
                chunk_id=item["chunk_id"],
                score=item.get("score"),
                snippet=_evidence_snippet(item["text"], question),
                document_id=item.get("document_id"),
            )
        )

    formatted_context = "\n".join(context_blocks)
    return f"<context>\n{formatted_context}\n</context>\n\nQuestion: {question}", citations


def _chat_messages(user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def generate_grounded_answer(
    question: str, context: list[dict[str, Any]]
) -> tuple[str, list[CitationReference]]:
    if not context:
        return NO_CONTEXT_ANSWER, []

    user_prompt, citations = _prepare_grounded_request(question, context)

    endpoint = resolve_endpoint("chat")
    client = get_client(endpoint)

    response = await client.chat.completions.create(
        model=endpoint.model,
        temperature=0.1,
        messages=_chat_messages(user_prompt),
    )

    raw_answer = response.choices[0].message.content or ""
    return raw_answer.strip(), citations


async def generate_grounded_stream(
    question: str, context: list[dict[str, Any]]
) -> AsyncGenerator[str, None]:
    """Streams SSE events (citations metadata followed by delta tokens and completion)."""
    if not context:
        yield f"event: citations\ndata: {json.dumps([])}\n\n"
        yield f"event: delta\ndata: {json.dumps({'text': NO_CONTEXT_ANSWER})}\n\n"
        yield f"event: done\ndata: {{}}\n\n"
        return

    user_prompt, citations = _prepare_grounded_request(question, context)
    citations_data = [citation.model_dump() for citation in citations]

    # 1. Send citations immediately so UI can render source cards
    yield f"event: citations\ndata: {json.dumps(citations_data)}\n\n"

    endpoint = resolve_endpoint("chat")
    client = get_client(endpoint)

    stream = await client.chat.completions.create(
        model=endpoint.model,
        temperature=0.1,
        messages=_chat_messages(user_prompt),
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta else None
        if delta:
            yield f"event: delta\ndata: {json.dumps({'text': delta})}\n\n"

    yield f"event: done\ndata: {{}}\n\n"


async def generate_answer(question: str, context: list[dict[str, Any]]) -> str:
    """Convenience wrapper returning answer string."""
    answer, _ = await generate_grounded_answer(question, context)
    return answer
