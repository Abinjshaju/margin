from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
import pymupdf as fitz
import pymupdf4llm
from fastapi import HTTPException, UploadFile
from openai import AsyncOpenAI

from margin.models.schemas import DocumentUploadResponse

MAX_PDF_BYTES = 25 * 1024 * 1024

_chroma_client: ClientAPI | None = None
_async_openai_client: AsyncOpenAI | None = None


def get_chroma_path() -> Path:
    data_directory = Path(os.getenv("MARGIN_DATA_DIR", "data")).expanduser().resolve()
    chroma_path = data_directory / "chroma"
    chroma_path.mkdir(parents=True, exist_ok=True)
    return chroma_path


def _validated_pdf_filename(filename: str | None, contents: bytes) -> str:
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    if len(contents) > MAX_PDF_BYTES:
        raise HTTPException(status_code=400, detail="File size exceeds maximum allowed limit (25 MB)")
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File content is not a valid PDF")
    return Path(filename).name


def get_async_openai_client() -> AsyncOpenAI:
    global _async_openai_client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not set")
    if _async_openai_client is None or _async_openai_client.api_key != api_key:
        _async_openai_client = AsyncOpenAI(api_key=api_key)
    return _async_openai_client


def get_chroma_collection():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(get_chroma_path()))
    return _chroma_client.get_or_create_collection(
        name="margin_documents",
        metadata={"hnsw:space": "cosine"},
    )


def _extract_pages_from_pdf(file_bytes: bytes) -> list[dict[str, Any]]:
    """Extracts structured Markdown and tables using pymupdf4llm while preserving page boundaries."""
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    pages: list[dict[str, Any]] = []

    # Attempt layout-aware markdown extraction (preserves tables and headers)
    try:
        md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False, force_ocr=False)
        for page_idx, p_data in enumerate(md_pages):
            text = (p_data.get("text") or "").strip()
            if text:
                pages.append({"page": page_idx + 1, "text": text})
    except Exception:
        # Graceful fallback to PyMuPDF standard extraction
        pages = []
        for page_idx, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_idx + 1, "text": text})

    doc.close()
    return pages



def _chunk_page_text(text: str, page: int, chunk_size: int = 4000, overlap: int = 300) -> list[dict[str, Any]]:
    """Chunks text within a single page, keeping intact tables and paragraphs."""
    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    # If the page content fits within chunk_size, keep whole to preserve full table structure
    if len(cleaned_text) <= chunk_size:
        return [{"text": cleaned_text, "page": page}]

    paragraphs = [p.strip() for p in cleaned_text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [cleaned_text]

    chunks: list[dict[str, Any]] = []
    current_chunk: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > chunk_size:
            if current_chunk:
                chunks.append({"text": "\n\n".join(current_chunk), "page": page})
                current_chunk = []
                current_len = 0

            step = max(1, chunk_size - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append({"text": piece, "page": page})
                if start + chunk_size >= len(para):
                    break
            continue

        separator_len = 2 if current_chunk else 0
        if current_len + separator_len + len(para) > chunk_size and current_chunk:
            combined = "\n\n".join(current_chunk).strip()
            if combined:
                chunks.append({"text": combined, "page": page})
            overlap_text = current_chunk[-1] if len(current_chunk[-1]) <= overlap else ""
            if overlap_text and len(overlap_text) + 2 + len(para) <= chunk_size:
                current_chunk = [overlap_text, para]
                current_len = len(overlap_text) + 2 + len(para)
            else:
                current_chunk = [para]
                current_len = len(para)
        else:
            current_chunk.append(para)
            current_len += separator_len + len(para)

    if current_chunk:
        combined = "\n\n".join([p for p in current_chunk if p]).strip()
        if combined:
            chunks.append({"text": combined, "page": page})

    return chunks



async def _embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_async_openai_client()
    batch_size = 100
    embeddings: list[list[float]] = []
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = await client.embeddings.create(
            model=model,
            input=batch,
        )
        embeddings.extend([item.embedding for item in response.data])

    return embeddings


async def process_document(file: UploadFile) -> DocumentUploadResponse:
    contents = await file.read(MAX_PDF_BYTES + 1)
    safe_filename = _validated_pdf_filename(file.filename, contents)

    pages = _extract_pages_from_pdf(contents)
    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in the uploaded PDF")

    all_chunks: list[dict[str, Any]] = []
    for page_item in pages:
        page_chunks = _chunk_page_text(page_item["text"], page=page_item["page"])
        all_chunks.extend(page_chunks)

    if not all_chunks:
        raise HTTPException(status_code=400, detail="Document could not be split into meaningful chunks")

    document_id = str(uuid.uuid4())
    chunk_texts = [c["text"] for c in all_chunks]
    embeddings = await _embed_texts(chunk_texts)
    collection = get_chroma_collection()

    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for index, chunk in enumerate(all_chunks):
        chunk_id = f"{document_id}-{index}"
        ids.append(chunk_id)
        metadatas.append(
            {
                "document_id": document_id,
                "filename": safe_filename,
                "page": int(chunk["page"]),
                "chunk_id": index,
            }
        )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunk_texts,
        metadatas=metadatas,
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=safe_filename,
        chunks=len(all_chunks),
        pages_processed=len(pages),
        status="indexed",
    )
