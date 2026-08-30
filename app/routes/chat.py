from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatRequest, ChatResponse
from app.services.generation import generate_grounded_answer
from app.services.retrieval import retrieve_context

router = APIRouter(prefix="", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        context = await retrieve_context(
            question=request.question,
            k=request.k,
            document_id=request.document_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

    if not context:
        return ChatResponse(
            answer="I couldn't find any relevant context in the uploaded documents.",
            citations=[],
            sources=[],
        )

    try:
        answer, citations = await generate_grounded_answer(request.question, context)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc

    return ChatResponse(
        answer=answer,
        citations=citations,
        sources=citations,
    )

