import os

from openai import OpenAI

from app.services.ingestion import _get_collection


def _embed_query(question: str) -> list[float]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")

    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        input=[question],
    )
    return response.data[0].embedding


def retrieve_context(question: str, k: int = 4) -> list[dict]:
    collection = _get_collection()
    query_embedding = _embed_query(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    items: list[dict] = []
    for idx, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][idx]
        items.append(
            {
                "text": document,
                "document": metadata.get("filename", "unknown.pdf"),
                "page": metadata.get("page"),
                "chunk_id": metadata.get("chunk_id", 0),
                "score": 1.0 - float(results["distances"][0][idx]),
            }
        )
    return items
