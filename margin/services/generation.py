import json
import logging
import os
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from openai.types.chat import ChatCompletionMessageParam

from margin.models.schemas import CitationReference
from margin.services.providers import get_client, resolve_endpoint
from margin.services.records import Candidate
from margin.services.tokens import count_tokens

PROMPT_TOKEN_BUDGET = 12_500

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: list[CitationReference]
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None


SYSTEM_PROMPT = (
    "You are a precise, grounded document QA assistant. Answer "
    "the user's question using ONLY the provided context.\n\n"
    "Grounding & Synthesis Rules:\n"
    "1. Every factual statement or key piece of information in "
    "your answer MUST include an inline citation citing the "
    "source number, for example [1] or [1, 2].\n"
    "2. Place citations directly after the sentence or clause they support.\n"
    "3. Synthesize information across narrative text, bullet points, and tables.\n"
    "4. If the context does not contain enough information to "
    "answer the question, state: 'I cannot determine the answer "
    "from the uploaded documents.'\n"
    "5. Do not make up facts or extrapolate beyond the provided text."
)
NO_CONTEXT_ANSWER = (
    "I couldn't find any relevant context in the uploaded documents to answer your question."
)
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
    return (
        f"{'...' if start else ''}{snippet}{'...' if start + max_chars < len(best_passage) else ''}"
    )


def _prepare_grounded_request(
    question: str,
    context: list[Candidate],
) -> tuple[str, list[CitationReference]]:
    context_blocks: list[str] = []
    citations: list[CitationReference] = []

    for source_id, item in enumerate(context, start=1):
        context_blocks.append(
            f"[{source_id}] (File: {item['document']}, Page: {item['page']})\n{item['text']}\n"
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


def _chat_messages(user_prompt: str) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_grounded_messages(
    question: str,
    context: list[Candidate],
) -> tuple[list[ChatCompletionMessageParam], list[CitationReference]]:
    """Build grounded system/user chat messages and matching citation metadata."""
    user_prompt, citations = _prepare_grounded_request(question, context)
    return _chat_messages(user_prompt), citations


def get_prompt_token_budget() -> int:
    """Return the prompt token budget from MARGIN_PROMPT_TOKENS or default."""
    raw = os.getenv("MARGIN_PROMPT_TOKENS")
    if raw is None:
        return PROMPT_TOKEN_BUDGET
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("MARGIN_PROMPT_TOKENS must be a positive integer") from exc
    if value < 1:
        raise ValueError("MARGIN_PROMPT_TOKENS must be a positive integer")
    return value


def prompt_fits_budget(
    question: str, context: list[Candidate], max_tokens: int | None = None
) -> bool:
    """Return whether grounded chat messages for context fit within the token budget."""
    budget = get_prompt_token_budget() if max_tokens is None else max_tokens
    messages, _ = build_grounded_messages(question, context)
    estimated = sum(
        count_tokens(msg["content"]) for msg in messages if isinstance(msg["content"], str)
    )
    return estimated <= budget


async def generate_answer_details(question: str, context: list[Candidate]) -> GeneratedAnswer:
    if not context:
        return GeneratedAnswer(NO_CONTEXT_ANSWER, [], 0, 0, None)

    messages, citations = build_grounded_messages(question, context)

    endpoint = resolve_endpoint("chat")
    client = get_client(endpoint)

    response = await client.chat.completions.create(
        model=endpoint.model,
        temperature=0.1,
        messages=messages,
    )

    choice = response.choices[0]
    raw_answer = choice.message.content or ""
    usage = getattr(response, "usage", None)
    raw_prompt = getattr(usage, "prompt_tokens", None) if usage else None
    raw_completion = getattr(usage, "completion_tokens", None) if usage else None
    prompt_tokens = int(raw_prompt) if raw_prompt is not None else None
    completion_tokens = int(raw_completion) if raw_completion is not None else None
    finish_reason = getattr(choice, "finish_reason", None)
    return GeneratedAnswer(
        text=raw_answer.strip(),
        citations=citations,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
    )


async def generate_grounded_answer(
    question: str, context: list[Candidate]
) -> tuple[str, list[CitationReference]]:
    result = await generate_answer_details(question, context)
    return result.text, result.citations


async def generate_grounded_stream(
    question: str, context: list[Candidate], reranked: bool | None
) -> AsyncGenerator[str, None]:
    """Send retrieval status, citations, answer deltas and completion in that order."""
    yield f"event: retrieval\ndata: {json.dumps({'reranked': reranked})}\n\n"
    if not context:
        yield f"event: citations\ndata: {json.dumps([])}\n\n"
        yield f"event: delta\ndata: {json.dumps({'text': NO_CONTEXT_ANSWER})}\n\n"
        yield "event: done\ndata: {}\n\n"
        return

    messages, citations = build_grounded_messages(question, context)
    citations_data = [citation.model_dump() for citation in citations]

    # 1. Send citations immediately so UI can render source cards
    yield f"event: citations\ndata: {json.dumps(citations_data)}\n\n"

    endpoint = resolve_endpoint("chat")
    client = get_client(endpoint)

    try:
        stream = await client.chat.completions.create(
            model=endpoint.model,
            temperature=0.1,
            messages=messages,
            stream=True,
        )

        async for chunk in stream:
            delta = (
                chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta else None
            )
            if delta:
                yield f"event: delta\ndata: {json.dumps({'text': delta})}\n\n"
    except Exception:
        logger.exception("Unexpected error during chat_stream_generation")
        error_payload = json.dumps(
            {"detail": "Answer generation failed due to an unexpected internal error."}
        )
        yield f"event: error\ndata: {error_payload}\n\n"
        return

    yield "event: done\ndata: {}\n\n"
