from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatRequest, ChatResponse, Source
from app.services.generation import generate_answer
from app.services.retrieval import retrieve_context

router = APIRouter(prefix="", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        context = retrieve_context(request.question, k=request.k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - broad fallback for runtime issues
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not context:
        return ChatResponse(answer="I couldn't find any relevant context in the uploaded documents.", sources=[])

    try:
        answer = generate_answer(request.question, context)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - broad fallback for runtime issues
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sources = [
        Source(
            document=item["document"],
            page=item.get("page"),
            chunk_id=item.get("chunk_id", 0),
            score=item.get("score"),
        )
        for item in context
    ]

    return ChatResponse(answer=answer, sources=sources)
