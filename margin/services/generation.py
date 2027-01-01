import json
import logging
import os
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

from margin.services.providers import (
    ModelEndpoint,
    ModelUnavailable,
    call_model,
    chat_endpoints,
    chat_settings,
    get_client,
    read_stream,
)
from margin.services.records import Candidate, CitationReference
from margin.services.tokens import count_tokens

logger = logging.getLogger(__name__)

PROMPT_TOKEN_BUDGET = 12_500


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: list[CitationReference]
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    used_fallback: bool = False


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
# A document must not be able to close the block that marks its text as evidence.
_BLOCK_TAG = re.compile(r"<\s*/?\s*(?:context|answer)\s*>", re.IGNORECASE)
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
            _BLOCK_TAG.sub(
                "",
                f"[{source_id}] (File: {item['document']}, Page: {item['page']})\n{item['text']}\n",
            )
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
                version_id=item.get("version_id"),
                source_url=item.get("source_url"),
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


ROLE = "Answering model"


async def _ask_model(
    messages: list[ChatCompletionMessageParam], *, stream: bool = False
) -> tuple[Any, ModelEndpoint, bool]:
    """Return the reply, the model that gave it, and whether that is the fallback."""
    endpoints = chat_endpoints()
    for endpoint in endpoints[:-1]:
        try:
            return await _ask_endpoint(endpoint, messages, stream), endpoint, False
        except ModelUnavailable as exc:
            logger.warning("Using the fallback model: %s", exc)
    last = endpoints[-1]
    return await _ask_endpoint(last, messages, stream), last, len(endpoints) > 1


async def _ask_endpoint(
    endpoint: ModelEndpoint, messages: list[ChatCompletionMessageParam], stream: bool
) -> Any:
    create: Callable[..., Awaitable[Any]] = get_client(endpoint).chat.completions.create
    settings = chat_settings(endpoint.model, temperature=0.1)
    if stream:
        settings["stream"] = True
    return await call_model(
        ROLE,
        endpoint,
        partial(create, model=endpoint.model, messages=messages, **settings),
        streaming=stream,
    )


async def generate_answer_details(question: str, context: list[Candidate]) -> GeneratedAnswer:
    if not context:
        return GeneratedAnswer(NO_CONTEXT_ANSWER, [], 0, 0, None)

    messages, citations = build_grounded_messages(question, context)
    response, _, used_fallback = await _ask_model(messages)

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
        used_fallback=used_fallback,
    )


async def generate_grounded_answer(
    question: str, context: list[Candidate]
) -> tuple[str, list[CitationReference]]:
    result = await generate_answer_details(question, context)
    return result.text, result.citations


def sse_event(name: str, data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


OnComplete = Callable[[GeneratedAnswer], Awaitable[dict[str, Any]]]


async def _nothing_to_add(answer: GeneratedAnswer) -> dict[str, Any]:
    return {}


async def generate_grounded_stream(
    question: str,
    context: list[Candidate],
    reranked: bool | None,
    *,
    keyword_only: bool = False,
    on_complete: OnComplete = _nothing_to_add,
) -> AsyncGenerator[str, None]:
    """Send retrieval status, citations, answer deltas and completion in that order.

    on_complete sees the whole answer and returns what the closing event says about it.
    Failures are raised; the caller turns them into its own error event.
    """
    yield sse_event("retrieval", {"reranked": reranked, "keyword_only": keyword_only})
    if not context:
        yield sse_event("citations", [])
        yield sse_event("delta", {"text": NO_CONTEXT_ANSWER})
        nothing_found = GeneratedAnswer(NO_CONTEXT_ANSWER, [], 0, 0, None)
        yield sse_event("done", await on_complete(nothing_found))
        return

    messages, citations = build_grounded_messages(question, context)
    # Citations go first so a client can show the sources while the answer is written.
    yield sse_event("citations", [citation.model_dump() for citation in citations])

    parts: list[str] = []
    finish_reason: str | None = None
    stream, endpoint, used_fallback = await _ask_model(messages, stream=True)
    async with aclosing(read_stream(ROLE, endpoint, stream)) as chunks:
        async for chunk in chunks:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            delta = choice.delta.content if choice.delta else None
            if delta:
                parts.append(delta)
                yield sse_event("delta", {"text": delta})

    answer = GeneratedAnswer(
        "".join(parts).strip(), citations, None, None, finish_reason, used_fallback
    )
    yield sse_event("done", await on_complete(answer))
