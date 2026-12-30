"""Shared document records; page numbers remain 1-indexed."""

from typing import NotRequired, TypedDict

from pydantic import BaseModel, Field

DEFAULT_PASSAGES = 8


class CitationReference(BaseModel):
    """One numbered source behind an answer, as returned to clients."""

    source_id: int = Field(..., description="Citation index matching [1], [2] in answer")
    document: str = Field(..., description="Source document filename")
    page: int = Field(..., description="1-indexed PDF page number")
    chunk_id: int = Field(..., description="Chunk sequence number")
    score: float | None = Field(default=None, description="Similarity score (0 to 1)")
    snippet: str = Field(..., description="Relevant text snippet from the chunk")
    document_id: str | None = Field(default=None, description="Unique document ID")
    version_id: str | None = Field(default=None, description="Exact version the passage is from")
    source_url: str | None = Field(default=None, description="Where the document came from")


class Page(TypedDict):
    text: str
    page: int


class IndexedChunk(Page):
    document_id: str
    filename: str
    chunk_id: int


class Candidate(TypedDict):
    text: str
    document: str
    document_id: str
    version_id: str
    source_url: str | None
    page: int
    chunk_id: int
    score: float
    rrf_score: NotRequired[float]
