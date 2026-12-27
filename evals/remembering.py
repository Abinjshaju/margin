"""Reuse candidate searches within one question, without changing their records."""

from margin.services.records import Candidate, IndexedChunk
from margin.services.search import SearchIndex


class RememberingIndex:
    def __init__(self, index: SearchIndex) -> None:
        self.index = index
        self.dense: dict[tuple[tuple[float, ...], int, str | None], list[Candidate]] = {}
        self.keyword: dict[tuple[str, int, str | None], list[Candidate]] = {}

    def begin_question(self, question: str) -> None:
        self.dense.clear()
        self.keyword.clear()

    def count(self) -> int:
        return self.index.count()

    def add(self, chunks: list[IndexedChunk], embeddings: list[list[float]]) -> None:
        self.begin_question("")
        self.index.add(chunks, embeddings)

    def delete(self, document_id: str) -> None:
        self.begin_question("")
        self.index.delete(document_id)

    def dense_search(
        self, vector: list[float], limit: int, document_id: str | None
    ) -> list[Candidate]:
        key = (tuple(vector), limit, document_id)
        if key not in self.dense:
            self.dense[key] = self.index.dense_search(vector, limit, document_id)
        return [item.copy() for item in self.dense[key]]

    def keyword_search(self, question: str, limit: int, document_id: str | None) -> list[Candidate]:
        key = (question, limit, document_id)
        if key not in self.keyword:
            self.keyword[key] = self.index.keyword_search(question, limit, document_id)
        return [item.copy() for item in self.keyword[key]]
