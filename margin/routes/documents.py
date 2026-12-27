import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from margin.models.schemas import DocumentUploadResponse
from margin.services.ingestion import process_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentUploadResponse)
async def upload_document(file: Annotated[UploadFile, File()]) -> DocumentUploadResponse:
    try:
        return await process_document(file)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - broad fallback for runtime issues
        logger.exception("Unexpected error during document_upload")
        raise HTTPException(
            status_code=500, detail="Document upload failed due to an unexpected internal error."
        ) from exc
