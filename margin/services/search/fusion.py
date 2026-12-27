"""Pure reciprocal rank fusion of candidate lists."""

from margin.services.records import Candidate


def reciprocal_rank_fusion(
    dense_results: list[Candidate],
    sparse_results: list[Candidate],
    rrf_k: int = 60,
    top_n: int = 25,
) -> list[Candidate]:
    """Combines dense and sparse candidate rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Candidate] = {}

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
    fused_items: list[Candidate] = []
    for key in sorted_keys:
        item = doc_map[key].copy()
        item["rrf_score"] = scores[key]
        fused_items.append(item)
    return fused_items


