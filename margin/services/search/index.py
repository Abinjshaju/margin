"""Storage and candidate search, independent of retrieval orchestration."""

from typing import Any, Protocol, cast

from chromadb.api.models.Collection import Collection
from chromadb.api.types import Embeddings, Metadata
from rank_bm25 import BM25Okapi

from margin.services.records import Candidate, IndexedChunk
from margin.services.search.bm25_cache import Bm25Entry, get_or_build_bm25, invalidate_bm25
from margin.services.search.config import RetrievalConfig, TokenizerMode
from margin.services.search.keywords import keyword_tokens

# Page Chroma get() reads to stay well below SQLite's SQL variable limit on large collections.
CHROMA_GET_PAGE_SIZE = 5000


class SearchIndex(Protocol):
    def add(self, chunks: list[IndexedChunk], embeddings: list[list[float]]) -> None: ...

    def delete(self, document_id: str) -> None: ...

    def count(self) -> int: ...

    def keyword_search(
        self, question: str, limit: int, document_id: str | None
    ) -> list[Candidate]: ...

    def dense_search(
        self, vector: list[float], limit: int, document_id: str | None
    ) -> list[Candidate]: ...

    def document_chunks(self, document_id: str) -> list[Candidate]: ...


class ChromaBm25Index:
    def __init__(self, collection: Collection, tokenizer: TokenizerMode) -> None:
        self.tokenizer: TokenizerMode = RetrievalConfig(tokenizer=tokenizer).tokenizer
        self.collection = collection

    def add(self, chunks: list[IndexedChunk], embeddings: list[list[float]]) -> None:
        """Store text plus document_id, filename, 1-indexed page, and chunk_id."""
        try:
            self.collection.add(
                ids=[f"{chunk['document_id']}-{chunk['chunk_id']}" for chunk in chunks],
                # Chroma's union of vector sequence types is invariant; values are valid vectors.
                embeddings=cast(Embeddings, embeddings),
                documents=[chunk["text"] for chunk in chunks],
                metadatas=[
                    {
                        "document_id": chunk["document_id"],
                        "filename": chunk["filename"],
                        "page": chunk["page"],
                        "chunk_id": chunk["chunk_id"],
                    }
                    for chunk in chunks
                ],
            )
        finally:
            invalidate_bm25(self.collection, {chunk["document_id"] for chunk in chunks})

    def delete(self, document_id: str) -> None:
        try:
            self.collection.delete(where={"document_id": document_id})
        finally:
            invalidate_bm25(self.collection, {document_id})

    def count(self) -> int:
        return self.collection.count()

    def dense_search(
        self, vector: list[float], limit: int, document_id: str | None
    ) -> list[Candidate]:
        query_params: dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": limit,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_id:
            query_params["where"] = {"document_id": document_id}

        results = self.collection.query(**query_params)
        document_batches = results.get("documents") if results else None
        if not document_batches or not document_batches[0]:
            return []

        documents = document_batches[0]
        metadata_batches = results.get("metadatas")
        distance_batches = results.get("distances")
        metadatas = metadata_batches[0] if metadata_batches else [{}] * len(documents)
        distances = distance_batches[0] if distance_batches else [0.0] * len(documents)
        space = (self.collection.metadata or {}).get("hnsw:space", "l2")
        candidates: list[Candidate] = []

        for idx, document in enumerate(documents):
            metadata = metadatas[idx] or {}
            raw_distance = float(distances[idx])
            if space == "cosine":
                similarity_score = 1.0 - raw_distance
            elif space == "ip":
                similarity_score = (raw_distance + 1.0) / 2.0
            else:
                similarity_score = 1.0 - (raw_distance / 2.0)
            similarity_score = max(0.0, min(1.0, similarity_score))
            candidates.append(_candidate(document, metadata, idx, similarity_score))
        return candidates

    def _read_all_chunks(self, document_id: str | None) -> tuple[list[str], list[Metadata]]:
        corpus: list[str] = []
        metas: list[Metadata] = []
        offset = 0
        while True:
            get_params: dict[str, Any] = {
                "include": ["documents", "metadatas"],
                "limit": CHROMA_GET_PAGE_SIZE,
                "offset": offset,
            }
            if document_id:
                get_params["where"] = {"document_id": document_id}
            page = self.collection.get(**get_params)
            docs = page.get("documents") if page else None
            if not docs:
                break
            page_metas = page.get("metadatas") or [{}] * len(docs)
            corpus.extend(docs)
            metas.extend(page_metas)
            if len(docs) < CHROMA_GET_PAGE_SIZE:
                break
            offset += len(docs)
        return corpus, metas

    def document_chunks(self, document_id: str) -> list[Candidate]:
        """Return all stored chunks for one document ordered by chunk_id."""
        if not document_id:
            raise ValueError("document_id is required")
        corpus, metas = self._read_all_chunks(document_id)
        candidates = [
            _candidate(doc, meta, idx, 0.0)
            for idx, (doc, meta) in enumerate(zip(corpus, metas, strict=False))
        ]
        candidates.sort(key=lambda item: item["chunk_id"])
        return candidates

    def _build_bm25_entry(self, document_id: str | None) -> Bm25Entry:
        corpus, stored_metas = self._read_all_chunks(document_id)
        if not corpus:
            return Bm25Entry(None, (), (), 0 if document_id is None else None)

        tokenized_corpus = [keyword_tokens(doc, self.tokenizer) for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus) if any(tokenized_corpus) else None
        expected_count = len(corpus) if document_id is None else None
        return Bm25Entry(bm25, tuple(corpus), tuple(stored_metas), expected_count)

    def keyword_search(self, question: str, limit: int, document_id: str | None) -> list[Candidate]:
        query_tokens = keyword_tokens(question, self.tokenizer)
        if not query_tokens:
            return []
        scope_id = document_id or None
        entry = get_or_build_bm25(
            self.collection,
            self.tokenizer,
            scope_id,
            lambda: self._build_bm25_entry(scope_id),
        )
        if entry.bm25 is None:
            return []

        bm25_scores = entry.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[
            :limit
        ]
        candidates: list[Candidate] = []
        for idx in top_indices:
            if bm25_scores[idx] <= 0:
                continue
            meta = entry.metadatas[idx] or {}
            candidates.append(_candidate(entry.documents[idx], meta, idx, float(bm25_scores[idx])))
        return candidates


def _candidate(text: str, metadata: Metadata, position: int, score: float) -> Candidate:
    page = cast(str | int | float | None, metadata.get("page"))
    return {
        "text": text,
        "document": cast(str, metadata.get("filename", "unknown.pdf")),
        "document_id": cast(str, metadata.get("document_id", "")),
        "page": int(page) if page is not None else 1,
        "chunk_id": int(cast(str | int | float, metadata.get("chunk_id", position))),
        "score": round(score, 4),
    }
