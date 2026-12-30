"""Shared FlashRank model lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flashrank import Ranker

_flashrank_ranker: Ranker | None = None
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"


def get_flashrank_ranker() -> Ranker:
    global _flashrank_ranker
    if _flashrank_ranker is None:
        from flashrank import Ranker

        _flashrank_ranker = Ranker(model_name=RERANKER_MODEL)
    return _flashrank_ranker
