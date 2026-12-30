"""FlashRank scoring and the existing fused-order fallback."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import cast

from margin.services.ranker import get_flashrank_ranker
from margin.services.records import Candidate
from margin.services.search.config import RetrievalConfig
from margin.services.tokens import shorten

logger = logging.getLogger(__name__)

# MiniLM's maximum input length includes both texts and their special tokens.
RERANKER_TOKEN_LIMIT = 512
# BERT pairs use [CLS] question [SEP] passage [SEP].
PAIR_SPECIAL_TOKENS = 3
RERANK_GROUP_SIZE = 4

# One dedicated worker thread serializes model scoring without event-loop affinity
# and keeps a cancelled running call from letting another start beside it.
_rerank_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")


def _rerank_groups(
    question: str, candidates: list[Candidate], k: int, chunking: str
) -> list[Candidate]:
    from flashrank import RerankRequest

    limit = RetrievalConfig(chunking=chunking).token_limit
    if limit is not None:
        question = shorten(question, RERANKER_TOKEN_LIMIT - PAIR_SPECIAL_TOKENS - limit)
    ranker = get_flashrank_ranker()
    scored: list[tuple[float, int, Candidate]] = []
    for start in range(0, len(candidates), RERANK_GROUP_SIZE):
        group = candidates[start : start + RERANK_GROUP_SIZE]
        passages = [
            {"id": start + offset, "text": candidate["text"], "meta": candidate}
            for offset, candidate in enumerate(group)
        ]
        results = ranker.rerank(RerankRequest(query=question, passages=passages))
        for result in results:
            raw_score = float(result["score"])
            item = cast(Candidate, result["meta"]).copy()
            item["score"] = round(raw_score, 4)
            scored.append((raw_score, len(scored), item))
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    return [entry[2] for entry in scored[:k]]


async def rerank_candidates(
    question: str, candidates: list[Candidate], k: int, enabled: bool, chunking: str = "chars-4000"
) -> tuple[list[Candidate], bool | None]:
    if not enabled or len(candidates) <= 1:
        return candidates[:k], None
    try:
        loop = asyncio.get_running_loop()
        items = await loop.run_in_executor(
            _rerank_executor, _rerank_groups, question, candidates, k, chunking
        )
        return items, True
    except Exception:
        # Download, initialization and scoring failures must not prevent an answer.
        logger.warning("Reranking failed; using fused candidate order", exc_info=True)
        return candidates[:k], False
