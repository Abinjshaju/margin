import os
from typing import Any

from app.services.ingestion import get_async_openai_client, get_chroma_collection


async def _embed_query(question: str) -> list[float]:
    client = get_async_openai_client()
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    response = await client.embeddings.create(
        model=model,
        input=[question],
    )
    return response.data[0].embedding


async def retrieve_context(question: str, k: int = 4, document_id: str | None = None) -> list[dict[str, Any]]:
    collection = get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return []

    n_results = min(k, total_docs)
    query_embedding = await _embed_query(question)

    query_params: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if document_id:
        query_params["where"] = {"document_id": document_id}

    results = collection.query(**query_params)

    if not results or not results.get("documents") or not results["documents"][0]:
        return []

    items: list[dict[str, Any]] = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
    distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)

    space = (collection.metadata or {}).get("hnsw:space", "l2")

    for idx, document in enumerate(documents):
        metadata = metadatas[idx] or {}
        raw_distance = float(distances[idx])

        # Convert distance to normalized similarity score [0.0, 1.0]
        if space == "cosine":
            similarity_score = 1.0 - raw_distance
        elif space == "ip":
            similarity_score = (raw_distance + 1.0) / 2.0
        else:  # Default Chroma space is squared L2 distance (for unit vectors: d = 2 - 2*cos => cos = 1 - d/2)
            similarity_score = 1.0 - (raw_distance / 2.0)

        similarity_score = max(0.0, min(1.0, similarity_score))

        page_val = metadata.get("page")
        page_num = int(page_val) if page_val is not None else 1

        items.append(
            {
                "text": document,
                "document": metadata.get("filename", "unknown.pdf"),
                "document_id": metadata.get("document_id"),
                "page": page_num,
                "chunk_id": int(metadata.get("chunk_id", idx)),
                "score": round(similarity_score, 4),
            }
        )
    return items

