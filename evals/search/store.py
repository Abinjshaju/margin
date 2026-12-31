"""Where an evaluation keeps its passages: the engine's library, or memory for offline runs."""

import math
from collections.abc import Awaitable, Callable
from typing import Protocol

from evals.records import Document
from evals.search.remembering import OFFLINE_SCOPE
from margin.scope import SearchScope
from margin.services.records import Candidate, Page
from margin.services.search import SearchIndex
from margin.services.search.sparse import sparse_document, sparse_query

EmbedDocuments = Callable[[list[str]], Awaitable[list[list[float]]]]


class PassageStore(Protocol):
    @property
    def scope(self) -> SearchScope: ...

    async def add(self, document: Document, pages: list[Page]) -> None: ...

    async def finish(self, chunk_count: int) -> SearchIndex:
        """Return the index once it holds exactly this many passages."""
        ...


def _cosine(left: list[float], right: list[float]) -> float:
    lengths = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right, strict=True)) / lengths if lengths else 0.0


class MemoryIndex:
    """Exact search over a few passages, with the engine's own keyword weights."""

    def __init__(self) -> None:
        self.passages: list[Candidate] = []
        self.vectors: list[list[float]] = []

    def add(self, passages: list[Candidate], vectors: list[list[float]]) -> None:
        self.passages.extend(passages)
        self.vectors.extend(vectors)

    def _in_scope(self, scope: SearchScope) -> list[int]:
        if scope.document_ids is None:
            return list(range(len(self.passages)))
        allowed = {str(document_id) for document_id in scope.document_ids}
        return [i for i, item in enumerate(self.passages) if item["document_id"] in allowed]

    def _best(self, scores: dict[int, float], limit: int) -> list[Candidate]:
        ranked = sorted(scores, key=lambda i: scores[i], reverse=True)[:limit]
        items = [self.passages[i].copy() for i in ranked]
        for item, i in zip(items, ranked, strict=True):
            item["score"] = round(scores[i], 4)
        return items

    async def has_passages(self, scope: SearchScope) -> bool:
        return bool(self._in_scope(scope))

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        return self._best(
            {i: _cosine(vector, self.vectors[i]) for i in self._in_scope(scope)}, limit
        )

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        query = sparse_query(question)
        weights = []
        for item in self.passages:
            document = sparse_document(item["text"])
            weights.append(dict(zip(document.indices, document.values, strict=True)))
        scores: dict[int, float] = {}
        for term, count in zip(query.indices, query.values, strict=True):
            found = sum(term in words for words in weights)
            idf = math.log(1 + (len(weights) - found + 0.5) / (found + 0.5))
            for i in self._in_scope(scope):
                if term in weights[i]:
                    scores[i] = scores.get(i, 0.0) + count * idf * weights[i][term]
        return self._best(scores, limit)

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        items = [self.passages[i] for i in self._in_scope(scope)]
        return sorted(
            (item.copy() for item in items if item["version_id"] == version_id),
            key=lambda item: item["chunk_id"],
        )


class MemoryStore:
    def __init__(self, embed: EmbedDocuments) -> None:
        self.scope = OFFLINE_SCOPE
        self.index = MemoryIndex()
        self._embed = embed

    async def add(self, document: Document, pages: list[Page]) -> None:
        passages: list[Candidate] = [
            {
                "text": page["text"],
                "document": document.title,
                "document_id": document.id,
                "version_id": document.id,
                "source_url": None,
                "page": page["page"],
                "chunk_id": position,
                "score": 0.0,
            }
            for position, page in enumerate(pages)
        ]
        self.index.add(passages, await self._embed([page["text"] for page in pages]))

    async def finish(self, chunk_count: int) -> SearchIndex:
        if len(self.index.passages) != chunk_count:
            raise ValueError("The offline index is incomplete")
        return self.index
