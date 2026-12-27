from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

from margin.models.schemas import DocumentUploadResponse
from margin.services.extraction import extract_pages
from margin.services.providers import embed_texts
from margin.services.records import IndexedChunk, Page
from margin.services.search import ChromaBm25Index
from margin.services.vector_store import get_chroma_collection

MAX_PDF_BYTES = 25 * 1024 * 1024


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


def _split_long_paragraph(text: str, page: int, chunk_size: int, overlap: int) -> list[Page]:
    chunks: list[Page] = []
    for start in range(0, len(text), max(1, chunk_size - overlap)):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append({"text": piece, "page": page})
        if start + chunk_size >= len(text):
            break
    return chunks


def _overlapping_paragraphs(previous: str, paragraph: str, size: int, overlap: int) -> list[str]:
    if len(previous) <= overlap and len(previous) + 2 + len(paragraph) <= size:
        return [previous, paragraph]
    return [paragraph]


def _chunk_page_text(
    text: str, page: int, chunk_size: int = 4000, overlap: int = 300
) -> list[Page]:
    """Keep paragraphs together and preserve the existing page-local overlap."""
    cleaned_text = text.strip()
    if not cleaned_text:
        return []
    if len(cleaned_text) <= chunk_size:
        return [{"text": cleaned_text, "page": page}]
    paragraphs = [part.strip() for part in cleaned_text.split("\n\n") if part.strip()]
    chunks: list[Page] = []
    current: list[str] = []
    current_length = 0
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append({"text": "\n\n".join(current), "page": page})
            chunks.extend(_split_long_paragraph(paragraph, page, chunk_size, overlap))
            current, current_length = [], 0
            continue
        separator_length = 2 if current else 0
        if current and current_length + separator_length + len(paragraph) > chunk_size:
            chunks.append({"text": "\n\n".join(current).strip(), "page": page})
            current = _overlapping_paragraphs(current[-1], paragraph, chunk_size, overlap)
            current_length = len("\n\n".join(current))
        else:
            current.append(paragraph)
            current_length += separator_length + len(paragraph)
    if current:
        chunks.append({"text": "\n\n".join(current).strip(), "page": page})
    return chunks


async def process_document(file: UploadFile) -> DocumentUploadResponse:
    contents = await file.read(MAX_PDF_BYTES + 1)
    safe_filename = _validated_pdf_filename(file.filename, contents)

    pages = extract_pages(contents)
    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in the uploaded PDF")

    all_chunks: list[Page] = []
    for page_item in pages:
        page_chunks = _chunk_page_text(page_item["text"], page=page_item["page"])
        all_chunks.extend(page_chunks)

    if not all_chunks:
        raise HTTPException(
            status_code=400, detail="Document could not be split into meaningful chunks"
        )

    document_id = str(uuid.uuid4())
    chunk_texts = [c["text"] for c in all_chunks]
    embeddings = await embed_texts(chunk_texts, kind="document")
    index = ChromaBm25Index(get_chroma_collection(), tokenizer="whitespace")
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
