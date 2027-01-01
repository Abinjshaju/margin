"""Connect the response cache to requests: what it is keyed by and how it is opened."""

from __future__ import annotations

import os
from dataclasses import astuple
from importlib.metadata import version
from typing import Any

from margin.engine import Engine
from margin.services.answer_checks import check_is_enabled
from margin.services.generation import SYSTEM_PROMPT, get_prompt_token_budget
from margin.services.planning import PLANNING_SYSTEM_PROMPT
from margin.services.providers import get_model_name
from margin.services.response_caching import CachePolicy, ResponseCache
from margin.services.search import RetrievalConfig
from margin.services.search.pipeline import embed_question


def response_cache(engine: Engine) -> ResponseCache:
    settings = engine.settings
    policy = CachePolicy(
        settings.cache_ttl_seconds, settings.cache_max_entries, settings.similar_cache_threshold
    )
    return ResponseCache(engine.pool, policy, embed_question)


def search_settings(config: RetrievalConfig, limit: int) -> dict[str, Any]:
    """What shapes a search besides the question and its scope."""
    return {
        "version": version("margin"),
        "config": astuple(config),
        "limit": limit,
        "embedding": get_model_name("embedding"),
    }


def answer_settings(limit: int) -> dict[str, Any]:
    """What shapes an answer besides the question and its scope."""
    return {
        **search_settings(RetrievalConfig.app_default(), limit),
        "chat": [os.getenv("MARGIN_CHAT_BASE_URL"), get_model_name("chat")],
        "prompts": [SYSTEM_PROMPT, PLANNING_SYSTEM_PROMPT],
        "budget": get_prompt_token_budget(),
        "minimum_score": os.getenv("MARGIN_MIN_EVIDENCE_SCORE"),
        "checked": check_is_enabled(),
    }
