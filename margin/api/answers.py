"""Cited answers, whole or as server-sent events."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import Any

import anyio
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from margin.api.auth import CurrentEngine, Reader
from margin.api.caching import answer_settings, response_cache
from margin.api.errors import describe
from margin.api.limits import Slots
from margin.api.schemas import AnswerOut, AnswerRequest
from margin.api.scoping import search_index, search_scope
from margin.services.answer_checks import check_answer
from margin.services.generation import (
    GeneratedAnswer,
    generate_answer_details,
    generate_grounded_stream,
    sse_event,
)
from margin.services.response_caching import Lookup, ResponseCache
from margin.services.retrieval import retrieve
from margin.services.search import SearchResult

router = APIRouter(prefix="/v1/answers", tags=["answers"])

# Proxies must pass events on as they come.
_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class _ClosingStream(StreamingResponse):
    """Close the event source and free the slot however the response ends."""

    def __init__(self, events: AsyncGenerator[str, None], release: Callable[[], None]) -> None:
        super().__init__(events, media_type="text/event-stream", headers=_STREAM_HEADERS)
        self._events = events
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self._events.aclose()
            finally:
                self._release()


async def _with_error_event(
    events: AsyncGenerator[str, None], request_id: str
) -> AsyncGenerator[str, None]:
    try:
        async for event in events:
            yield event
    except Exception as exc:
        yield sse_event("error", describe(exc, request_id).body(request_id))
    finally:
        await events.aclose()


def _replay(stored: AnswerOut) -> AsyncGenerator[str, None]:
    """A stored answer as the same events a new one sends."""

    async def events() -> AsyncGenerator[str, None]:
        status = stored.model_dump(include={"reranked", "keyword_only", "cached"})
        yield sse_event("retrieval", status)
        yield sse_event("citations", [citation.model_dump() for citation in stored.citations])
        yield sse_event("delta", {"text": stored.answer})
        yield sse_event(
            "done", stored.model_dump(include={"answered", "invalid_citations", "grounded"})
        )

    return events()


def _stored_answer(lookup: Lookup) -> AnswerOut | None:
    if lookup.payload is None:
        return None
    return AnswerOut.model_validate({**lookup.payload, "cached": lookup.match})


def _nothing() -> None:
    """A stored answer took no slot, so there is none to give back."""


class _Writer:
    """Answer one question, check the result and keep it if it is good enough to reuse."""

    def __init__(self, question: str, result: SearchResult, cache: ResponseCache, lookup: Lookup):
        self._question = question
        self._result = result
        self._cache = cache
        self._ticket = lookup.ticket

    async def whole(self) -> AnswerOut:
        generated = await generate_answer_details(self._question, self._result.items)
        return await self._finish(generated)

    def stream(self) -> AsyncGenerator[str, None]:
        return generate_grounded_stream(
            self._question,
            self._result.items,
            self._result.reranked,
            keyword_only=self._result.keyword_only,
            on_complete=self._closing_event,
        )

    async def _closing_event(self, generated: GeneratedAnswer) -> dict[str, Any]:
        answer = await self._finish(generated)
        return answer.model_dump(include={"answered", "invalid_citations", "grounded"})

    async def _finish(self, generated: GeneratedAnswer) -> AnswerOut:
        checks = await check_answer(self._question, generated, self._result.items)
        answer = AnswerOut(
            answer=generated.text,
            citations=generated.citations,
            reranked=self._result.reranked,
            keyword_only=self._result.keyword_only,
            answered=checks.answered,
            invalid_citations=checks.invalid_citations,
            grounded=checks.grounded,
        )
        makeshift = self._result.degraded or generated.used_fallback
        if checks.passed and not makeshift and generated.finish_reason != "length":
            await self._cache.store(self._ticket, answer.model_dump(exclude={"cached"}))
        return answer


@router.post("", response_model=AnswerOut)
async def answer_question(
    body: AnswerRequest, request: Request, principal: Reader, engine: CurrentEngine
) -> AnswerOut | Response:
    scope = await search_scope(engine, principal.scope, body)
    cache = response_cache(engine)
    lookup = Lookup()
    if scope is not None:
        lookup = await cache.find(
            "answer", scope, body.question, answer_settings(body.limit), fresh=body.fresh
        )
    if (stored := _stored_answer(lookup)) is not None:
        return _ClosingStream(_replay(stored), _nothing) if body.stream else stored

    slots: Slots = request.app.state.answer_slots
    await slots.acquire()
    handed_to_stream = False
    try:
        # Retrieval runs before the response starts, so its failures are real status codes.
        result = SearchResult([], None, {})
        if scope is not None:
            result = await retrieve(body.question, scope, search_index(engine), k=body.limit)
        writer = _Writer(body.question, result, cache, lookup)
        if body.stream:
            events = _with_error_event(writer.stream(), request.state.request_id)
            handed_to_stream = True
            return _ClosingStream(events, slots.release)
        return await writer.whole()
    finally:
        if not handed_to_stream:
            slots.release()
