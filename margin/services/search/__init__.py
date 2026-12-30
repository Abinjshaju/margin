"""Public search contracts and pipeline."""

from margin.services.search.config import RetrievalConfig
from margin.services.search.expansion import expand_matches
from margin.services.search.index import SearchIndex
from margin.services.search.pipeline import SearchResult, search
from margin.services.search.steps import search_in_steps

__all__ = [
    "RetrievalConfig",
    "SearchIndex",
    "SearchResult",
    "expand_matches",
    "search",
    "search_in_steps",
]
