from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Iterator

from flashrank import Ranker, RerankRequest

from margin.services.ingestion import get_chroma_collection
from margin.services.models import embed_texts
from margin.services.index import ChromaBm25Index, SearchIndex
from margin.services.search_config import RetrievalConfig

_flashrank_ranker: Ranker | None = None


def get_flashrank_ranker() -> Ranker:
    global _flashrank_ranker
    if _flashrank_ranker is None:
        _flashrank_ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return _flashrank_ranker


async def _embed_query(question: str) -> list[float]:
    return (await embed_texts([question], kind="query"))[0]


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


@dataclass
class SearchResult:
    items: list[dict[str, Any]]
    reranked: bool | None
    timings_ms: dict[str, float]


@contextmanager
def _time_stage(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        timings[stage] = (perf_counter() - started) * 1000


async def search(
    question: str,
    k: int,
    document_id: str | None,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vector: list[float] | None = None,
) -> SearchResult:
    """Run enabled candidate searches, fusion, and optional reranking."""
    started = perf_counter()
    timings = {stage: 0.0 for stage in ("embedding", "dense", "keyword", "fusion", "rerank")}

    def finish(items: list[dict[str, Any]], reranked: bool | None = None) -> SearchResult:
        timings["total"] = (perf_counter() - started) * 1000
        return SearchResult(items=items, reranked=reranked, timings_ms=timings)

    total_docs = index.count()
    if total_docs == 0:
        return finish([])
    candidate_k = min(config.candidate_k, total_docs)

    dense_candidates: list[dict[str, Any]] = []
    if config.dense:
        if query_vector is None:
            with _time_stage(timings, "embedding"):
                query_vector = await _embed_query(question)
        with _time_stage(timings, "dense"):
            dense_candidates = index.dense_search(query_vector, candidate_k, document_id)
        # Preserve the baseline's early return when the dense query has no hits.
        if not dense_candidates:
            return finish([])

    sparse_candidates: list[dict[str, Any]] = []
    if config.keyword:
        with _time_stage(timings, "keyword"):
            sparse_candidates = index.keyword_search(question, candidate_k, document_id)

    with _time_stage(timings, "fusion"):
        fused_candidates = _reciprocal_rank_fusion(dense_candidates, sparse_candidates, top_n=candidate_k)
        if not fused_candidates:
            fused_candidates = dense_candidates

    reranked: bool | None = None
    if config.rerank and len(fused_candidates) > 1:
        with _time_stage(timings, "rerank"):
            try:
                ranker = get_flashrank_ranker()
                passages = [
                    {"id": idx, "text": item["text"], "meta": item}
                    for idx, item in enumerate(fused_candidates)
                ]
                reranked_results = ranker.rerank(RerankRequest(query=question, passages=passages))
                final_items = []
                for result in reranked_results[:k]:
                    item = dict(result["meta"])
                    item["score"] = round(float(result["score"]), 4)
                    final_items.append(item)
                reranked = True
            except Exception:
                final_items = fused_candidates[:k]
                reranked = False
        return finish(final_items, reranked)
    return finish(fused_candidates[:k])


async def retrieve_context(
    question: str,
    k: int = 5,
    document_id: str | None = None,
    use_reranker: bool = True,
    *,
    config: RetrievalConfig | None = None,
) -> list[dict[str, Any]]:
    """Compatibility entry point returning only the retrieved evidence items."""
    config = config if config is not None else RetrievalConfig.baseline()
    if not use_reranker:
        config = replace(config, rerank=False)
    index = ChromaBm25Index(get_chroma_collection(), tokenizer=config.tokenizer)
    return (await search(question, k, document_id, config, index)).items
