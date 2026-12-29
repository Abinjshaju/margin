from pydantic import BaseModel, Field

from margin.services.records import DEFAULT_PASSAGES


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="User question")
    k: int = Field(
        default=DEFAULT_PASSAGES,
        ge=1,
        le=20,
        description=(
            "Number of matching places in the documents to retrieve "
            "(one place crossing pages can produce multiple sources)"
        ),
    )
    document_id: str | None = Field(default=None, description="Optional document ID filter")


class CitationReference(BaseModel):
    source_id: int = Field(..., description="Citation index matching [1], [2] in answer")
    document: str = Field(..., description="Source document filename")
    page: int = Field(..., description="1-indexed PDF page number")
    chunk_id: int = Field(..., description="Chunk sequence number")
    score: float | None = Field(default=None, description="Similarity score (0 to 1)")
    snippet: str = Field(..., description="Relevant text snippet from the chunk")
    document_id: str | None = Field(default=None, description="Unique document ID")


class Source(CitationReference):
    """Backwards compatibility alias for CitationReference."""

    pass


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationReference] = []
    sources: list[CitationReference] = []
    reranked: bool | None = Field(
        default=None,
        description="True if reranked; false if reranking failed; null if disabled or unnecessary",
    )


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    pages_processed: int
    status: str
