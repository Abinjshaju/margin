from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from margin.models.schemas import ChatRequest, ChatResponse
from margin.services.generation import generate_grounded_answer, generate_grounded_stream
from margin.services.retrieval import retrieve

router = APIRouter(prefix="", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = await retrieve(
            question=request.question,
            k=request.k,
            document_id=request.document_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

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
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc

    return ChatResponse(
        answer=answer,
        citations=citations,
        sources=citations,
        reranked=result.reranked,
    )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    try:
        result = await retrieve(
            question=request.question,
            k=request.k,
            document_id=request.document_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

    return StreamingResponse(
        generate_grounded_stream(request.question, result.items, reranked=result.reranked),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
