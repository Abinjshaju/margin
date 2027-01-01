"""Matching passages: one search with reranking, no planning and no expansion."""

from __future__ import annotations

from dataclasses import replace

from fastapi import APIRouter, Request

from margin.api.auth import CurrentEngine, Reader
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
    scope = await search_scope(engine, principal.scope, body.document_ids)
    config = replace(RetrievalConfig.app_default(), steps=False, expand=False)
    async with request.app.state.search_slots.hold():
        result = await search(body.question, body.limit, scope, config, search_index(engine))
    return SearchOut(
        passages=[_passage(item) for item in result.items],
        reranked=result.reranked,
        keyword_only=result.keyword_only,
    )
