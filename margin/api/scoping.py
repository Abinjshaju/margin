"""What a search or an answer may look through."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from margin.engine import Engine
from margin.scope import LibraryScope, SearchScope
from margin.services.search.qdrant_index import QdrantIndex
from margin.storage import documents


async def search_scope(
    engine: Engine, library: LibraryScope, document_ids: Sequence[UUID] | None
) -> SearchScope:
    """Refuse the whole request if any listed document is unknown, foreign or not published."""
    if document_ids is None:
        return SearchScope(library=library)
    unique = tuple(dict.fromkeys(document_ids))
    await documents.require_all(engine.pool, library, unique)
    return SearchScope(library=library, document_ids=unique)


def search_index(engine: Engine) -> QdrantIndex:
    assert engine.qdrant is not None
    return QdrantIndex(engine.pool, engine.qdrant, engine.alias_name)
