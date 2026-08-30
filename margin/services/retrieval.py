import os
from typing import Any
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

from margin.services.ingestion import get_async_openai_client, get_chroma_collection

_flashrank_ranker: Ranker | None = None


def get_flashrank_ranker() -> Ranker:
    global _flashrank_ranker
    if _flashrank_ranker is None:
        _flashrank_ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return _flashrank_ranker


async def _embed_query(question: str) -> list[float]:
    client = get_async_openai_client()
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    response = await client.embeddings.create(
        model=model,
        input=[question],
    )
    return response.data[0].embedding


def _reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    rrf_k: int = 60,
    top_n: int = 25,
) -> list[dict[str, Any]]:
    """Combines dense and sparse candidate rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(dense_results):
        key = f"{item['document_id']}-{item['chunk_id']}"
        doc_map[key] = item
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank + 1))

    for rank, item in enumerate(sparse_results):
        key = f"{item['document_id']}-{item['chunk_id']}"
        if key not in doc_map:
            doc_map[key] = item
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank + 1))

    sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[:top_n]
    fused_items = []
    for key in sorted_keys:
        item = dict(doc_map[key])
        item["rrf_score"] = scores[key]
        fused_items.append(item)
    return fused_items


async def retrieve_context(
    question: str,
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
) -> list[dict[str, Any]]:
    collection = get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return []

    candidate_k = min(25, total_docs)
    query_embedding = await _embed_query(question)

    # 1. Dense Vector Search (Candidate Pool)
    query_params: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": candidate_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if document_id:
        query_params["where"] = {"document_id": document_id}

    results = collection.query(**query_params)
    if not results or not results.get("documents") or not results["documents"][0]:
        return []

    dense_candidates: list[dict[str, Any]] = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
    distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)

    space = (collection.metadata or {}).get("hnsw:space", "l2")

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
        page_num = int(page_val) if page_val is not None else 1

        dense_candidates.append(
            {
                "text": document,
                "document": metadata.get("filename", "unknown.pdf"),
                "document_id": metadata.get("document_id", ""),
                "page": page_num,
                "chunk_id": int(metadata.get("chunk_id", idx)),
                "score": round(similarity_score, 4),
            }
        )

    # 2. Sparse BM25 Keyword Search
    get_params: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if document_id:
        get_params["where"] = {"document_id": document_id}
    all_stored = collection.get(**get_params)

    sparse_candidates: list[dict[str, Any]] = []
    if all_stored and all_stored.get("documents") and len(all_stored["documents"]) > 0:
        corpus = all_stored["documents"]
        stored_metas = all_stored["metadatas"] or [{}] * len(corpus)
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = question.lower().split()
        bm25_scores = bm25.get_scores(query_tokens)

        top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:candidate_k]
        for idx in top_indices:
            if bm25_scores[idx] <= 0:
                continue
            meta = stored_metas[idx] or {}
            page_val = meta.get("page")
            sparse_candidates.append(
                {
                    "text": corpus[idx],
                    "document": meta.get("filename", "unknown.pdf"),
                    "document_id": meta.get("document_id", ""),
                    "page": int(page_val) if page_val is not None else 1,
                    "chunk_id": int(meta.get("chunk_id", idx)),
                    "score": round(float(bm25_scores[idx]), 4),
                }
            )

    # 3. Merge via Reciprocal Rank Fusion (RRF)
    fused_candidates = _reciprocal_rank_fusion(dense_candidates, sparse_candidates, top_n=candidate_k)
    if not fused_candidates:
        fused_candidates = dense_candidates

    # 4. FlashRank Cross-Encoder Reranking
    if use_reranker and len(fused_candidates) > 1:
        try:
            ranker = get_flashrank_ranker()
            passages = [
                {"id": idx, "text": item["text"], "meta": item}
                for idx, item in enumerate(fused_candidates)
            ]
            rerank_request = RerankRequest(query=question, passages=passages)
            reranked_results = ranker.rerank(rerank_request)

            final_items = []
            for r in reranked_results[:k]:
                item = dict(r["meta"])
                item["score"] = round(float(r["score"]), 4)
                final_items.append(item)
            return final_items
        except Exception:
            return fused_candidates[:k]

    return fused_candidates[:k]


