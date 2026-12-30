"""Shared document records; page numbers remain 1-indexed."""

from typing import NotRequired, TypedDict

DEFAULT_PASSAGES = 8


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
