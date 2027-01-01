"""Run the original question plus planned queries and merge by weighted rank."""

from margin.scope import SearchScope
from margin.services.records import Candidate
from margin.services.search.config import RetrievalConfig
from margin.services.search.index import SearchIndex
from margin.services.search.pipeline import SearchResult, search

STEP_RRF_K = 10
ORIGINAL_QUERY_WEIGHT = 2
PLANNED_QUERY_WEIGHT = 1


def _merge_step_results(
    weighted_results: list[tuple[SearchResult, int]],
    k: int,
) -> list[Candidate]:
    rrf_scores: dict[tuple[str, int], float] = {}
    best_by_key: dict[tuple[str, int], tuple[int, Candidate]] = {}

    for result, weight in weighted_results:
        for rank, item in enumerate(result.items, start=1):
            key = (item["version_id"], item["chunk_id"])
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (weight / (STEP_RRF_K + rank))
            if key not in best_by_key or rank < best_by_key[key][0]:
                best_by_key[key] = (rank, item.copy())

    ordered_keys = sorted(rrf_scores, key=lambda key: -rrf_scores[key])
    return [best_by_key[key][1] for key in ordered_keys[:k]]


def _sum_timings(results: list[SearchResult]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for result in results:
        for stage, ms in result.timings_ms.items():
            totals[stage] = totals.get(stage, 0.0) + ms
    return totals


async def search_in_steps(
    question: str,
    queries: list[str],
    k: int,
    scope: SearchScope,
    config: RetrievalConfig,
    index: SearchIndex,
    query_vectors: dict[str, list[float]] | None = None,
) -> SearchResult:
    """Run original + planned searches with candidate_k each and merge by weighted rank."""
    vectors = query_vectors or {}
    if not queries:
        return await search(question, k, scope, config, index, query_vector=vectors.get(question))

    original = await search(
        question,
        config.candidate_k,
        scope,
        config,
        index,
        query_vector=vectors.get(question),
    )
    weighted: list[tuple[SearchResult, int]] = [(original, ORIGINAL_QUERY_WEIGHT)]
    for query in queries:
        step_result = await search(
            query,
            config.candidate_k,
            scope,
            config,
            index,
            query_vector=vectors.get(query),
        )
        weighted.append((step_result, PLANNED_QUERY_WEIGHT))

    all_results = [res for res, _ in weighted]
    reranked: bool | None = (
        False if any(res.reranked is False for res in all_results) else original.reranked
    )
    return SearchResult(
        items=_merge_step_results(weighted, k),
        reranked=reranked,
        timings_ms=_sum_timings(all_results),
        keyword_only=any(res.keyword_only for res in all_results),
    )
