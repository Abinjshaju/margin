"""Reuse candidate searches within one question, without changing their records."""

from uuid import UUID

from margin.scope import LibraryScope, SearchScope
from margin.services.records import Candidate
from margin.services.search import SearchIndex

# Offline runs have no library; every real run is scoped to its own benchmark library.
OFFLINE_SCOPE = SearchScope(
    library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000001"))
)


class RememberingIndex:
    def __init__(self, index: SearchIndex) -> None:
        self.index = index
        self.dense: dict[tuple[SearchScope, tuple[float, ...], int], list[Candidate]] = {}
        self.keyword: dict[tuple[SearchScope, str, int], list[Candidate]] = {}
        self.doc_chunks: dict[tuple[SearchScope, str], list[Candidate]] = {}

    def begin_question(self) -> None:
        self.dense.clear()
        self.keyword.clear()
        self.doc_chunks.clear()

    async def has_passages(self, scope: SearchScope) -> bool:
        return await self.index.has_passages(scope)

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        key = (scope, tuple(vector), limit)
        if key not in self.dense:
            self.dense[key] = await self.index.dense_search(scope, vector, limit)
        return [item.copy() for item in self.dense[key]]

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        key = (scope, question, limit)
        if key not in self.keyword:
            self.keyword[key] = await self.index.keyword_search(scope, question, limit)
        return [item.copy() for item in self.keyword[key]]

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        key = (scope, version_id)
        if key not in self.doc_chunks:
            self.doc_chunks[key] = await self.index.document_chunks(scope, version_id)
        return [item.copy() for item in self.doc_chunks[key]]
