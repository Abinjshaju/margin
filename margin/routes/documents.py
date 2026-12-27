from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from margin.models.schemas import DocumentUploadResponse
from margin.services.ingestion import process_document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentUploadResponse)
async def upload_document(file: Annotated[UploadFile, File()]) -> DocumentUploadResponse:
    try:
        return await process_document(file)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - broad fallback for runtime issues
        raise HTTPException(status_code=500, detail=str(exc)) from exc
