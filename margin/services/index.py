"""Storage and candidate search, independent of retrieval orchestration."""

from typing import Any, Protocol

from rank_bm25 import BM25Okapi


class SearchIndex(Protocol):
    def add(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> None: ...

    def delete(self, document_id: str) -> None: ...

    def count(self) -> int: ...

    def keyword_search(self, question: str, limit: int, document_id: str | None) -> list[dict[str, Any]]: ...

    def dense_search(self, vector: list[float], limit: int, document_id: str | None) -> list[dict[str, Any]]: ...


class ChromaBm25Index:
    def __init__(self, collection: Any, tokenizer: str):
        if tokenizer != "whitespace":
            raise ValueError(f"Unsupported tokenizer: {tokenizer}")
        self.collection = collection

    def add(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> None:
        """Store text plus document_id, filename, 1-indexed page, and chunk_id."""
        self.collection.add(
            ids=[f"{chunk['document_id']}-{chunk['chunk_id']}" for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{key: chunk[key] for key in ("document_id", "filename", "page", "chunk_id")}
                       for chunk in chunks],
        )

    def delete(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self.collection.count()

    def dense_search(self, vector: list[float], limit: int, document_id: str | None) -> list[dict[str, Any]]:
        query_params: dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": limit,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_id:
            query_params["where"] = {"document_id": document_id}

        results = self.collection.query(**query_params)
        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)
        space = (self.collection.metadata or {}).get("hnsw:space", "l2")
        candidates: list[dict[str, Any]] = []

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
            page_val = metadata.get("page")
            candidates.append({
                "text": document,
                "document": metadata.get("filename", "unknown.pdf"),
                "document_id": metadata.get("document_id", ""),
                "page": int(page_val) if page_val is not None else 1,
                "chunk_id": int(metadata.get("chunk_id", idx)),
                "score": round(similarity_score, 4),
            })
        return candidates

    def keyword_search(self, question: str, limit: int, document_id: str | None) -> list[dict[str, Any]]:
        get_params: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if document_id:
            get_params["where"] = {"document_id": document_id}
        all_stored = self.collection.get(**get_params)
        if not all_stored or not all_stored.get("documents"):
            return []

        corpus = all_stored["documents"]
        stored_metas = all_stored["metadatas"] or [{}] * len(corpus)
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(question.lower().split())
        top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:limit]
        candidates: list[dict[str, Any]] = []
        for idx in top_indices:
            if bm25_scores[idx] <= 0:
                continue
            meta = stored_metas[idx] or {}
            page_val = meta.get("page")
            candidates.append({
                "text": corpus[idx],
                "document": meta.get("filename", "unknown.pdf"),
                "document_id": meta.get("document_id", ""),
                "page": int(page_val) if page_val is not None else 1,
                "chunk_id": int(meta.get("chunk_id", idx)),
                "score": round(float(bm25_scores[idx]), 4),
            })
        return candidates
