"""FlashRank scoring and the existing fused-order fallback."""

import logging
from typing import cast

from flashrank import RerankRequest

from margin.services.ranker import get_flashrank_ranker
from margin.services.records import Candidate
from margin.services.search.config import RetrievalConfig
from margin.services.tokens import shorten

logger = logging.getLogger(__name__)

# MiniLM's maximum input length includes both texts and their special tokens.
RERANKER_TOKEN_LIMIT = 512
# BERT pairs use [CLS] question [SEP] passage [SEP].
PAIR_SPECIAL_TOKENS = 3


def rerank_candidates(
    question: str, candidates: list[Candidate], k: int, enabled: bool, chunking: str = "chars-4000"
) -> tuple[list[Candidate], bool | None]:
    if not enabled or len(candidates) <= 1:
        return candidates[:k], None
    try:
        limit = RetrievalConfig(chunking=chunking).token_limit
        if limit is not None:
            question = shorten(question, RERANKER_TOKEN_LIMIT - PAIR_SPECIAL_TOKENS - limit)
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
