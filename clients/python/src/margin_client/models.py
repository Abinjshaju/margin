"""What Margin returns. Fields added to the API later are ignored."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal, TypeVar

T = TypeVar("T")
Cached = Literal["exact", "similar"]


def _build(cls: type[T], data: Mapping[str, Any], **parsed: Any) -> T:
    names = {known.name for known in fields(cls)}  # type: ignore[arg-type]
    known = {name: value for name, value in data.items() if name in names}
    return cls(**{**known, **parsed})


@dataclass(frozen=True)
class Library:
    """The library a key opens."""

    id: str
    name: str
    can_write: bool
    access: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Library:
        return _build(cls, data)


@dataclass(frozen=True)
class Reason:
    code: str
    message: str


@dataclass(frozen=True)
class Job:
    """Background work: an import or a deletion."""

    id: str
    kind: str
    document_id: str | None
    version_id: str | None
    status: str
    phase: str | None
    done: int
    total: int
    reason: Reason | None
    next_attempt_at: str | None
    created_at: str
    finished_at: str | None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Job:
        reason = data["reason"]
        return _build(cls, data, reason=_build(Reason, reason) if reason else None)


@dataclass(frozen=True)
class Document:
    """A document. `status` is `importing`, `ready` or `failed`."""

    id: str
    version_id: str
    source_id: str | None
    source_url: str | None
    filename: str
    media_type: str
    metadata: dict[str, str]
    status: str
    pages: int | None
    passages: int
    latest_job: Job
    created_at: str
    access: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Document:
        return _build(cls, data, latest_job=Job.parse(data["latest_job"]))


@dataclass(frozen=True)
class DocumentPage:
    items: list[Document]
    next_cursor: str | None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> DocumentPage:
        return cls([Document.parse(item) for item in data["items"]], data["next_cursor"])


@dataclass(frozen=True)
class Upload:
    """An accepted file: the document it became and the job importing it."""

    document: Document
    job: Job

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Upload:
        return cls(Document.parse(data["document"]), Job.parse(data["job"]))


@dataclass(frozen=True)
class Passage:
    """A piece of a document that matches a question. `page` starts at 1."""

    document_id: str
    version_id: str
    document: str
    page: int
    passage: int
    score: float
    text: str
    source_url: str | None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Passage:
        return _build(cls, data)


@dataclass(frozen=True)
class SearchResult:
    """`keyword_only` means the embedding model was down, so only matching words were found."""

    passages: list[Passage]
    reranked: bool | None
    keyword_only: bool = False
    cached: Cached | None = None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> SearchResult:
        return _build(cls, data, passages=[Passage.parse(item) for item in data["passages"]])


@dataclass(frozen=True)
class Citation:
    """The source behind a number: `[1]` in an answer is `source_id` 1. `page` starts at 1."""

    source_id: int
    document: str
    page: int
    chunk_id: int
    score: float | None
    snippet: str
    document_id: str | None
    version_id: str | None
    source_url: str | None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Citation:
        return _build(cls, data)


@dataclass(frozen=True)
class Answer:
    """An answer with its numbered sources.

    `answered` is False when the documents did not hold the answer. `invalid_citations` are
    numbers in the text that no source has. `grounded` says whether a second check found every
    statement in the sources, and is None without that check.
    """

    answer: str
    citations: list[Citation]
    reranked: bool | None
    keyword_only: bool = False
    answered: bool = True
    invalid_citations: list[int] = field(default_factory=list)
    grounded: bool | None = None
    cached: Cached | None = None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> Answer:
        citations = [Citation.parse(item) for item in data["citations"]]
        return _build(cls, data, citations=citations)
