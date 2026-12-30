"""What the search pipeline needs from a passage index."""

from typing import Protocol

from margin.scope import SearchScope
from margin.services.records import Candidate


class SearchIndex(Protocol):
    async def has_passages(self, scope: SearchScope) -> bool: ...

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]: ...

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]: ...

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]: ...
