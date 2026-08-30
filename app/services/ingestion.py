import os
import uuid
from pathlib import Path

import fitz
from fastapi import HTTPException, UploadFile
from openai import OpenAI

from app.models.schemas import DocumentUploadResponse

CHROMA_PATH = Path(__file__).resolve().parents[2] / "data" / "chroma"


def _get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not set")
    return OpenAI(api_key=api_key)


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break
        start = max(start + chunk_size - overlap, end - overlap)

    return chunks


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # pragma: no cover - depends on PDF library behavior
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    pages: list[str] = []
    for page in pdf:
        text = page.get_text("text")
        if text:
            pages.append(text)
    pdf.close()
    return "\n\n".join(pages)


def _embed_texts(texts: list[str]) -> list[list[float]]:
    client = _get_openai_client()
    response = client.embeddings.create(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        input=texts,
    )
    return [item.embedding for item in response.data]


def _get_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(name="basic_rag_documents")


async def process_document(file: UploadFile) -> DocumentUploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    contents = await file.read()
    text = _extract_text_from_pdf(contents)
    chunks = _chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in the uploaded PDF")

    document_id = str(uuid.uuid4())
    embeddings = _embed_texts(chunks)
    collection = _get_collection()

    ids: list[str] = []
    metadatas: list[dict] = []
    for index, chunk in enumerate(chunks):
        chunk_id = f"{document_id}-{index}"
        ids.append(chunk_id)
        metadatas.append(
            {
                "document_id": document_id,
                "filename": file.filename,
                "chunk_id": index,
            }
        )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        chunks=len(chunks),
        status="indexed",
    )
