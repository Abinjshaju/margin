"""Upload, list, read, download and delete documents."""

from __future__ import annotations

from typing import Annotated, Any
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from margin.api.auth import CurrentEngine, Reader, Writer
from margin.api.schemas import (
    DeleteOut,
    DocumentListOut,
    DocumentOut,
    JobOut,
    StatusFilter,
    UploadOut,
)
from margin.api.upload import read_upload
from margin.engine import Engine
from margin.errors import NotFound
from margin.imports.accept import accept_upload
from margin.scope import LibraryScope
from margin.storage import deletion, documents, job_views, originals

router = APIRouter(prefix="/v1/documents", tags=["documents"])

_UPLOAD_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "source_id": {"type": "string"},
                        "source_url": {"type": "string"},
                        "metadata": {"type": "string", "description": "A JSON object of text"},
                        "access": {
                            "type": "string",
                            "description": "Access groups of the key, separated by commas",
                        },
                    },
                }
            }
        },
    }
}


async def _document(engine: Engine, scope: LibraryScope, document_id: UUID) -> DocumentOut:
    record = await documents.get(engine.pool, scope, document_id)
    if record is None:
        raise NotFound("Document not found")
    return DocumentOut.of(record, scope)


async def _job(engine: Engine, scope: LibraryScope, job_id: UUID) -> JobOut:
    record = await job_views.get(engine.pool, scope, job_id)
    if record is None:
        raise NotFound("Job not found")
    return JobOut.of(record)


@router.post("", status_code=202, response_model=UploadOut, openapi_extra=_UPLOAD_BODY)
async def upload_document(request: Request, principal: Writer, engine: CurrentEngine) -> UploadOut:
    async with read_upload(request) as upload:
        accepted = await accept_upload(engine, principal.scope, upload)
    return UploadOut(
        document=await _document(engine, principal.scope, accepted.document_id),
        job=await _job(engine, principal.scope, accepted.job_id),
    )


@router.get("", response_model=DocumentListOut)
async def list_documents(
    principal: Reader,
    engine: CurrentEngine,
    status: StatusFilter | None = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> DocumentListOut:
    page = await documents.list_page(
        engine.pool, principal.scope, status=status, cursor=cursor, limit=limit
    )
    return DocumentListOut(
        items=[DocumentOut.of(record, principal.scope) for record in page.items],
        next_cursor=page.next_cursor,
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(document_id: UUID, principal: Reader, engine: CurrentEngine) -> DocumentOut:
    return await _document(engine, principal.scope, document_id)


@router.get("/{document_id}/file", response_class=FileResponse)
async def get_file(
    document_id: UUID,
    principal: Reader,
    engine: CurrentEngine,
    version_id: UUID | None = None,
) -> FileResponse:
    original = await originals.find(engine.pool, principal.scope, document_id, version_id)
    if original is None:
        raise NotFound("Document not found")
    path = engine.files.open(principal.scope.library_id, original.version_id)
    # Text is never served as something a browser would run.
    media_type = original.media_type
    if media_type != "application/pdf":
        media_type = "text/plain; charset=utf-8"
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(original.filename, safe='')}",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox; default-src 'none'",
        },
    )


@router.delete("/{document_id}", status_code=202, response_model=DeleteOut)
async def delete_document(document_id: UUID, principal: Writer, engine: CurrentEngine) -> DeleteOut:
    job_id = await deletion.start(engine.pool, principal.scope, document_id)
    return DeleteOut(job=await _job(engine, principal.scope, job_id))
