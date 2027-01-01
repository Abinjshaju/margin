"""Matching passages: one search with reranking, no planning and no expansion."""

from __future__ import annotations

from dataclasses import replace

from fastapi import APIRouter, Request

from margin.api.auth import CurrentEngine, Reader
from margin.api.caching import response_cache, search_settings
from margin.api.schemas import PassageOut, SearchOut, SearchRequest
from margin.api.scoping import search_index, search_scope
from margin.services.records import Candidate
from margin.services.search import RetrievalConfig, search

router = APIRouter(prefix="/v1/search", tags=["search"])


def _passage(candidate: Candidate) -> PassageOut:
    return PassageOut(
        document_id=candidate["document_id"],
        version_id=candidate["version_id"],
        document=candidate["document"],
        page=candidate["page"],
        passage=candidate["chunk_id"],
        score=candidate["score"],
        text=candidate["text"],
        source_url=candidate["source_url"],
    )


@router.post("", response_model=SearchOut)
async def search_passages(
    body: SearchRequest, request: Request, principal: Reader, engine: CurrentEngine
) -> SearchOut:
    scope = await search_scope(engine, principal.scope, body)
    if scope is None:
        return SearchOut(passages=[], reranked=None)
    config = replace(RetrievalConfig.app_default(), steps=False, expand=False)
    cache = response_cache(engine)
    lookup = await cache.find(
        "search", scope, body.question, search_settings(config, body.limit), fresh=body.fresh
    )
    if lookup.payload is not None:
        return SearchOut.model_validate({**lookup.payload, "cached": lookup.match})
    async with request.app.state.search_slots.hold():
        result = await search(body.question, body.limit, scope, config, search_index(engine))
    found = SearchOut(
        passages=[_passage(item) for item in result.items],
        reranked=result.reranked,
        keyword_only=result.keyword_only,
    )
    if not result.degraded:
        await cache.store(lookup.ticket, found.model_dump(exclude={"cached"}))
    return found
