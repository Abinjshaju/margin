from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import DocumentUploadResponse
from app.services.ingestion import process_document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    try:
        return await process_document(file)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - broad fallback for runtime issues
        raise HTTPException(status_code=500, detail=str(exc)) from exc
