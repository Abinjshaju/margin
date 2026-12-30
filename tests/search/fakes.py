"""In-memory SearchIndex fake for offline search, expansion, and scope tests."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from uuid import UUID

from margin.scope import SearchScope
from margin.services.records import Candidate
from margin.services.search.keywords import keyword_tokens


@dataclass(frozen=True)
class StoredPassage:
    library_id: UUID
    access: tuple[str, ...]
    document_id: str
    version_id: str
    source_url: str | None
    filename: str
    page: int
    chunk_id: int
    text: str
    embedding: list[float]


def _cosine(left: list[float], right: list[float]) -> float:
    denom = sqrt(sum(x * x for x in left)) * sqrt(sum(y * y for y in right))
    if denom == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(left, right, strict=False)) / denom


class FakeSearchIndex:
    """In-memory SearchIndex enforcing library, access, and document_ids filtering."""

    def __init__(self, passages: list[StoredPassage] | None = None) -> None:
        self.passages: list[StoredPassage] = list(passages or [])
        self.calls: list[tuple[str, SearchScope]] = []

    def _matching(self, scope: SearchScope) -> list[StoredPassage]:
        allowed_access = set(scope.library.access)
        doc_filter = (
            {str(doc_id) for doc_id in scope.document_ids}
            if scope.document_ids is not None
            else None
        )
        return [
            passage
            for passage in self.passages
            if passage.library_id == scope.library.library_id
            and bool(allowed_access.intersection(passage.access))
            and (doc_filter is None or passage.document_id in doc_filter)
        ]

    @staticmethod
    def _to_candidate(passage: StoredPassage, score: float) -> Candidate:
        return {
            "text": passage.text,
            "document": passage.filename,
            "document_id": passage.document_id,
            "version_id": passage.version_id,
            "source_url": passage.source_url,
            "page": passage.page,
            "chunk_id": passage.chunk_id,
            "score": round(score, 4),
        }

    async def has_passages(self, scope: SearchScope) -> bool:
        self.calls.append(("has_passages", scope))
        return bool(self._matching(scope))

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        self.calls.append(("dense_search", scope))
        scored = [
            (passage, _cosine(vector, passage.embedding)) for passage in self._matching(scope)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [self._to_candidate(passage, score) for passage, score in scored[:limit]]

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        self.calls.append(("keyword_search", scope))
        q_tokens = set(keyword_tokens(question, "whitespace"))
        if not q_tokens:
            return []
        scored: list[tuple[StoredPassage, float]] = []
        for passage in self._matching(scope):
            p_tokens = keyword_tokens(passage.text, "whitespace")
            overlap = sum(1 for token in p_tokens if token in q_tokens)
            if overlap > 0:
                scored.append((passage, float(overlap)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [self._to_candidate(passage, score) for passage, score in scored[:limit]]

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        self.calls.append(("document_chunks", scope))
        chunks = [
            self._to_candidate(passage, 0.0)
            for passage in self._matching(scope)
            if passage.version_id == version_id
        ]
        chunks.sort(key=lambda item: item["chunk_id"])
        return chunks
