"""What a search or an answer may look through."""

from __future__ import annotations

from margin.api.schemas import SearchRequest
from margin.engine import Engine
from margin.errors import InvalidRequest
from margin.scope import LibraryScope, SearchScope
from margin.services.search.qdrant_index import QdrantIndex
from margin.storage import documents

# Qdrant receives the matching documents as a list, so a filter must narrow the search down.
MAX_FILTERED_DOCUMENTS = 5_000


async def search_scope(
    engine: Engine, library: LibraryScope, body: SearchRequest
) -> SearchScope | None:
    """Return the scope, or None if the filter matches no document.

    The whole request is refused if any listed document is unknown, foreign or not published.
    """
    listed = None
    if body.document_ids is not None:
        listed = tuple(dict.fromkeys(body.document_ids))
        await documents.require_all(engine.pool, library, listed)
    if body.filter is None:
        return SearchScope(library=library, document_ids=listed)
    matching = await documents.matching_ids(
        engine.pool, library, body.filter.conditions(), listed, MAX_FILTERED_DOCUMENTS + 1
    )
    if len(matching) > MAX_FILTERED_DOCUMENTS:
        raise InvalidRequest(
            f"The filter matches more than {MAX_FILTERED_DOCUMENTS} documents; narrow it down"
        )
    return SearchScope(library=library, document_ids=tuple(matching)) if matching else None


def search_index(engine: Engine) -> QdrantIndex:
    assert engine.qdrant is not None
    return QdrantIndex(engine.pool, engine.qdrant, engine.alias_name)
