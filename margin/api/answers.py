"""Cited answers, whole or as server-sent events."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable

import anyio
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from margin.api.auth import CurrentEngine, Reader
from margin.api.errors import describe
from margin.api.limits import Slots
from margin.api.schemas import AnswerOut, AnswerRequest
from margin.api.scoping import search_index, search_scope
from margin.services.generation import (
    generate_answer_details,
    generate_grounded_stream,
    sse_event,
)
from margin.services.retrieval import retrieve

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


@router.post("", response_model=AnswerOut)
async def answer_question(
    body: AnswerRequest, request: Request, principal: Reader, engine: CurrentEngine
) -> AnswerOut | Response:
    scope = await search_scope(engine, principal.scope, body.document_ids)
    slots: Slots = request.app.state.answer_slots
    await slots.acquire()
    handed_to_stream = False
    try:
        # Retrieval runs before the response starts, so its failures are real status codes.
        result = await retrieve(body.question, scope, search_index(engine), k=body.limit)
        if body.stream:
            events = generate_grounded_stream(
                body.question, result.items, result.reranked, keyword_only=result.keyword_only
            )
            handed_to_stream = True
            return _ClosingStream(
                _with_error_event(events, request.state.request_id), slots.release
            )
        generated = await generate_answer_details(body.question, result.items)
        return AnswerOut(
            answer=generated.text,
            citations=generated.citations,
            reranked=result.reranked,
            keyword_only=result.keyword_only,
        )
    finally:
        if not handed_to_stream:
            slots.release()
