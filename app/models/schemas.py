from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    document: str
    page: int | None = None
    chunk_id: int
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = []


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    status: str
