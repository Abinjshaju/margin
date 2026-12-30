"""PDF upload into the Chroma collection."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel

from evals.chroma.store import get_chroma_collection
from margin.reading import PdfLimits, UnreadableDocument, read_pdf
from margin.services.chunking import chunk_text
from margin.services.providers import embed_texts
from margin.services.records import IndexedChunk, Page
from margin.services.search import ChromaBm25Index, RetrievalConfig

MAX_PDF_BYTES = 25 * 1024 * 1024


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    pages_processed: int
    status: str


def _validated_pdf_filename(filename: str | None, contents: bytes) -> str:
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    if len(contents) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=400, detail="File size exceeds maximum allowed limit (25 MB)"
        )
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File content is not a valid PDF")
    return Path(filename).name


async def process_document(file: UploadFile) -> DocumentUploadResponse:
    contents = await file.read(MAX_PDF_BYTES + 1)
    safe_filename = _validated_pdf_filename(file.filename, contents)

    try:
        pages = read_pdf(contents, PdfLimits())
    except UnreadableDocument as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc.reason}") from exc
    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in the uploaded PDF")

    config = RetrievalConfig.app_default()
    all_chunks: list[Page] = []
    for page_item in pages:
        page_chunks = chunk_text(page_item["text"], page_item["page"], config.chunking)
        all_chunks.extend(page_chunks)

    if not all_chunks:
        raise HTTPException(
            status_code=400, detail="Document could not be split into meaningful chunks"
        )

    document_id = str(uuid.uuid4())
    chunk_texts = [c["text"] for c in all_chunks]
    embeddings = await embed_texts(chunk_texts, kind="document")
    index = ChromaBm25Index(get_chroma_collection(), tokenizer=config.tokenizer)
    indexed_chunks: list[IndexedChunk] = [
        {
            "text": chunk["text"],
            "document_id": document_id,
            "filename": safe_filename,
            "page": int(chunk["page"]),
            "chunk_id": chunk_id,
        }
        for chunk_id, chunk in enumerate(all_chunks)
    ]
    index.add(indexed_chunks, embeddings)

    return DocumentUploadResponse(
        document_id=document_id,
        filename=safe_filename,
        chunks=len(all_chunks),
        pages_processed=len(pages),
        status="indexed",
    )
