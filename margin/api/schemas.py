"""Request and response bodies."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from margin.services.records import DEFAULT_PASSAGES, CitationReference
from margin.storage.documents import DocumentRecord
from margin.storage.job_views import JobRecord


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class LibraryOut(BaseModel):
    id: UUID
    name: str
    can_write: bool


class ReasonOut(BaseModel):
    code: str
    message: str


class JobOut(BaseModel):
    id: UUID
    kind: str
    document_id: UUID | None
    version_id: UUID | None
    status: str
    phase: str | None
    done: int
    total: int
    reason: ReasonOut | None
    next_attempt_at: datetime | None
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, job: JobRecord) -> JobOut:
        reason = None
        if job.reason_code is not None:
            reason = ReasonOut(code=job.reason_code, message=job.reason or job.reason_code)
        return cls(
            id=job.id,
            kind=job.kind,
            document_id=job.document_id,
            version_id=job.version_id,
            status=job.state,
            phase=job.phase,
            done=job.done,
            total=job.total,
            reason=reason,
            next_attempt_at=job.next_attempt_at,
            created_at=job.created_at,
            finished_at=job.finished_at,
        )


class DocumentOut(BaseModel):
    id: UUID
    version_id: UUID
    source_id: str | None
    source_url: str | None
    filename: str
    media_type: str
    metadata: dict[str, str]
    status: str
    pages: int | None
    passages: int
    latest_job: JobOut
    created_at: datetime

    @classmethod
    def of(cls, document: DocumentRecord) -> DocumentOut:
        # An accepted upload always has a version and a job.
        assert document.version_id and document.filename and document.media_type
        assert document.status and document.latest_job
        return cls(
            id=document.id,
            version_id=document.version_id,
            source_id=document.source_id,
            source_url=document.source_url,
            filename=document.filename,
            media_type=document.media_type,
            metadata=document.metadata,
            status=document.status,
            pages=document.pages,
            passages=document.passages,
            latest_job=JobOut.of(document.latest_job),
            created_at=document.created_at,
        )


class UploadOut(BaseModel):
    document: DocumentOut
    job: JobOut


class DeleteOut(BaseModel):
    job: JobOut


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    next_cursor: str | None


StatusFilter = Literal["importing", "ready", "failed"]


class SearchRequest(BaseModel):
    # A misspelled filter must fail rather than silently search the whole library.
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=100)
    limit: int = Field(default=DEFAULT_PASSAGES, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _encodable(cls, value: str) -> str:
        value.encode("utf-8")
        return value


class AnswerRequest(SearchRequest):
    stream: bool = False


class PassageOut(BaseModel):
    document_id: str
    version_id: str
    document: str
    page: int
    passage: int
    score: float
    text: str
    source_url: str | None


class SearchOut(BaseModel):
    passages: list[PassageOut]
    reranked: bool | None
    keyword_only: bool = False


class AnswerOut(BaseModel):
    answer: str
    citations: list[CitationReference]
    reranked: bool | None
    keyword_only: bool = False
