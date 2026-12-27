"""FlashRank lifecycle, scoring and the existing fused-order fallback."""

import logging
from typing import cast

from flashrank import Ranker, RerankRequest

from margin.services.records import Candidate

logger = logging.getLogger(__name__)

_flashrank_ranker: Ranker | None = None
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"


def get_flashrank_ranker() -> Ranker:
    global _flashrank_ranker
    if _flashrank_ranker is None:
        _flashrank_ranker = Ranker(model_name=RERANKER_MODEL)
    return _flashrank_ranker


def rerank_candidates(
    question: str, candidates: list[Candidate], k: int, enabled: bool
) -> tuple[list[Candidate], bool | None]:
    if not enabled or len(candidates) <= 1:
        return candidates[:k], None
    try:
        ranker = get_flashrank_ranker()
        passages = [
            {"id": position, "text": candidate["text"], "meta": candidate}
            for position, candidate in enumerate(candidates)
        ]
        results = ranker.rerank(RerankRequest(query=question, passages=passages))
        items: list[Candidate] = []
        for result in results[:k]:
            item = cast(Candidate, result["meta"]).copy()
            item["score"] = round(float(result["score"]), 4)
            items.append(item)
        return items, True
    except Exception:
        # Download, initialization and scoring failures must not prevent an answer.
        logger.warning("Reranking failed; using fused candidate order", exc_info=True)
        return candidates[:k], False
