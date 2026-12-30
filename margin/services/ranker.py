"""Shared FlashRank model lifecycle."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flashrank import Ranker

# The library that runs the reranker reports usage to Microsoft unless this is set before it loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

_flashrank_ranker: Ranker | None = None
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"
DEFAULT_MODEL_DIR = "/tmp"  # FlashRank's own default


def get_flashrank_ranker() -> Ranker:
    global _flashrank_ranker
    if _flashrank_ranker is None:
        from flashrank import Ranker

        # The Docker image brings the model along; elsewhere FlashRank downloads it once.
        model_dir = os.getenv("MARGIN_MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR
        _flashrank_ranker = Ranker(model_name=RERANKER_MODEL, cache_dir=model_dir)
    return _flashrank_ranker
