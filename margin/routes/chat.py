import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from margin.models.schemas import ChatRequest, ChatResponse
from margin.services.generation import generate_grounded_answer, generate_grounded_stream
from margin.services.retrieval import retrieve, scope_and_index_for_document
from margin.services.search import RetrievalConfig

logger = logging.getLogger(__name__)
router = APIRouter(prefix="", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        scope, index = scope_and_index_for_document(
            request.document_id, RetrievalConfig.app_default().tokenizer
        )
        result = await retrieve(
            question=request.question,
            scope=scope,
            index=index,
            k=request.k,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during chat_retrieval")
        raise HTTPException(
            status_code=500, detail="Retrieval failed due to an unexpected internal error."
        ) from exc

    if not result.items:
        return ChatResponse(
            answer="I couldn't find any relevant context in the uploaded documents.",
            citations=[],
            sources=[],
            reranked=result.reranked,
        )

    try:
        answer, citations = await generate_grounded_answer(request.question, result.items)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during chat_generation")
        raise HTTPException(
            status_code=500, detail="Answer generation failed due to an unexpected internal error."
        ) from exc

    return ChatResponse(
        answer=answer,
        citations=citations,
        sources=citations,
        reranked=result.reranked,
    )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    try:
        scope, index = scope_and_index_for_document(
            request.document_id, RetrievalConfig.app_default().tokenizer
        )
        result = await retrieve(
            question=request.question,
            scope=scope,
            index=index,
            k=request.k,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during chat_stream_retrieval")
        raise HTTPException(
            status_code=500, detail="Retrieval failed due to an unexpected internal error."
        ) from exc

    return StreamingResponse(
        generate_grounded_stream(request.question, result.items, reranked=result.reranked),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
