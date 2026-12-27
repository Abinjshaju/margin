"""Process-wide LRU cache for BM25 indexes, scoped by collection, tokenizer, and document."""

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata
from rank_bm25 import BM25Okapi

from margin.services.search.config import RetrievalConfig, TokenizerMode

MAX_ENTRIES = 8
CacheKey = tuple[tuple[object, object], TokenizerMode, str | None]


@dataclass(frozen=True)
class Bm25Entry:
    bm25: BM25Okapi | None
    documents: tuple[str, ...]
    metadatas: tuple[Metadata, ...]
    expected_count: int | None


def _collection_identity(collection: Collection) -> tuple[object, object]:
    collection_id = getattr(collection, "id", None)
    client = getattr(collection, "_client", None)
    return (
        collection_id if collection_id is not None else id(collection),
        id(client) if client is not None else id(collection),
    )


class Bm25Cache:
    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[CacheKey, Bm25Entry] = OrderedDict()
        self._versions: dict[tuple[object, object], int] = {}

    def get_or_build(
        self,
        collection: Collection,
        tokenizer: TokenizerMode,
        document_id: str | None,
        builder: Callable[[], Bm25Entry],
    ) -> Bm25Entry:
        col_id = _collection_identity(collection)
        key: CacheKey = (col_id, tokenizer, document_id)
        current_count = collection.count() if document_id is None else None
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if document_id is None and entry.expected_count != current_count:
                    self._entries.pop(key, None)
                else:
                    self._entries.move_to_end(key)
                    return entry
            version = self._versions.get(col_id, 0)

        built = builder()

        with self._lock:
            if self._versions.get(col_id, 0) == version:
                self._entries[key] = built
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
        return built

    def invalidate(self, collection: Collection, document_ids: set[str]) -> None:
        col_id = _collection_identity(collection)
        scopes: set[str | None] = {None, *document_ids}
        with self._lock:
            self._versions[col_id] = self._versions.get(col_id, 0) + 1
            for tokenizer in RetrievalConfig.TOKENIZER_OPTIONS:
                for scope in scopes:
                    self._entries.pop((col_id, tokenizer, scope), None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._versions.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)


_cache = Bm25Cache()


def get_or_build_bm25(
    collection: Collection,
    tokenizer: TokenizerMode,
    document_id: str | None,
    builder: Callable[[], Bm25Entry],
) -> Bm25Entry:
    return _cache.get_or_build(collection, tokenizer, document_id, builder)


def invalidate_bm25(collection: Collection, document_ids: set[str]) -> None:
    _cache.invalidate(collection, document_ids)


def clear_bm25_cache() -> None:
    _cache.clear()


def cache_size() -> int:
    return _cache.size()
