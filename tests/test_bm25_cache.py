import asyncio
import threading
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID

import chromadb
import pytest

from margin.scope import LibraryScope, SearchScope
from margin.services.records import IndexedChunk
from margin.services.search import ChromaBm25Index, RetrievalConfig, search
from margin.services.search import bm25_cache as bm25_cache_module

_SCOPE = SearchScope(library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000")))


def _kw(index: ChromaBm25Index, question: str, limit: int = 5, document_id: str | None = None):
    scoped = ChromaBm25Index(index.collection, index.tokenizer, document_id=document_id)
    return asyncio.run(scoped.keyword_search(_SCOPE, question, limit))


def _chunk(doc_id: str, chunk_id: int, text: str, filename: str = "doc.pdf") -> IndexedChunk:
    return {
        "text": text,
        "document_id": doc_id,
        "filename": filename,
        "page": chunk_id + 1,
        "chunk_id": chunk_id,
    }


def _collection(tmp_path: Path, folder: str = "db", name: str = "test_docs"):
    client = chromadb.PersistentClient(path=str(tmp_path / folder))
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def test_second_question_reuses_bm25_without_reading_chroma_or_rebuilding(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "alpha revenue growth"),
            _chunk("d1", 1, "beta operating margin"),
            _chunk("d1", 2, "filler factory notes"),
        ],
        [[1.0, 0.0], [0.0, 1.0], [0.2, 0.2]],
    )
    with (
        patch.object(collection, "get", wraps=collection.get) as get_spy,
        patch(
            "margin.services.search.index.BM25Okapi", wraps=bm25_cache_module.BM25Okapi
        ) as bm25_spy,
    ):
        first = asyncio.run(
            ChromaBm25Index(collection, "whitespace", document_id="d1").keyword_search(
                _SCOPE, "alpha", 5
            )
        )
        second = asyncio.run(
            ChromaBm25Index(collection, "whitespace", document_id="d1").keyword_search(
                _SCOPE, "beta", 5
            )
        )
    assert [row["chunk_id"] for row in first] == [0]
    assert [row["chunk_id"] for row in second] == [1]
    assert get_spy.call_count == 1
    assert bm25_spy.call_count == 1


def test_add_and_delete_refresh_document_and_all_scopes(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "initial alpha"),
            _chunk("d1", 1, "filler one"),
            _chunk("d1", 2, "filler two"),
            _chunk("d2", 0, "other beta"),
        ],
        [[1.0], [0.1], [0.2], [0.5]],
    )

    assert [r["document_id"] for r in _kw(index, "alpha", 5, "d1")] == ["d1"]
    assert [r["document_id"] for r in _kw(index, "alpha", 5, None)] == ["d1"]

    index.add([_chunk("d1", 3, "added gamma")], [[0.8]])
    assert [r["chunk_id"] for r in _kw(index, "gamma", 5, "d1")] == [3]
    assert [r["chunk_id"] for r in _kw(index, "gamma", 5, None)] == [3]

    index.delete("d1")
    assert _kw(index, "gamma", 5, "d1") == []
    assert _kw(index, "gamma", 5, None) == []
    # Add two more filler documents so beta has positive IDF in the all-documents scope.
    index.add([_chunk("d3", 0, "filler three"), _chunk("d4", 0, "filler four")], [[0.1], [0.2]])
    assert [r["document_id"] for r in _kw(index, "beta", 5, None)] == ["d2"]


def test_all_documents_scope_rebuilds_if_collection_count_changes_externally(
    tmp_path: Path,
) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "alpha one"),
            _chunk("d1", 1, "filler two"),
            _chunk("d1", 2, "filler three"),
        ],
        [[1.0], [0.2], [0.3]],
    )
    assert len(_kw(index, "alpha", 5, None)) == 1

    # Bypass ChromaBm25Index.add to simulate another code path modifying the collection.
    collection.add(
        ids=["d2-0"],
        embeddings=[[0.5]],
        documents=["zebra external"],
        metadatas=[{"document_id": "d2", "filename": "ext.pdf", "page": 1, "chunk_id": 0}],
    )
    results = _kw(index, "zebra", 5, None)
    assert [row["document_id"] for row in results] == ["d2"]


def test_cached_scores_order_and_ties_match_fresh_build_exactly(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "normalized")
    chunks = [
        _chunk("d1", 0, "Revenue grew 10% in Q1"),
        _chunk("d1", 1, "Operating margin rose in Q1"),
        _chunk("d1", 2, "Unrelated filler text"),
        _chunk("d2", 0, "Revenue grew 10% in Q2"),
        _chunk("d3", 0, "Unrelated factory notes"),
    ]
    index.add(chunks, [[1.0], [0.8], [0.2], [0.6], [0.1]])

    for doc_scope in ("d1", None):
        cached_first = _kw(index, "revenue grew", 5, doc_scope)
        cached_second = _kw(index, "revenue grew", 5, doc_scope)
        bm25_cache_module.clear_bm25_cache()
        fresh = _kw(index, "revenue grew", 5, doc_scope)
        assert cached_first and cached_first == fresh
        assert cached_second == fresh


def test_lru_keeps_at_most_eight_scopes_in_memory(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    chunks = [_chunk(f"d{i}", 0, f"term{i} shared") for i in range(10)]
    index.add(chunks, [[float(i)] for i in range(10)])

    for i in range(8):
        _kw(index, f"term{i}", 5, f"d{i}")
    assert bm25_cache_module.cache_size() == 8

    # Touch d0 so d1 becomes the least recently used scope.
    _kw(index, "term0", 5, "d0")
    _kw(index, "term8", 5, "d8")
    assert bm25_cache_module.cache_size() == 8

    with patch.object(collection, "get", wraps=collection.get) as get_spy:
        _kw(index, "term0", 5, "d0")
        assert get_spy.call_count == 0
        _kw(index, "term1", 5, "d1")
        assert get_spy.call_count == 1


def test_two_databases_with_same_document_id_and_collection_name_are_isolated(
    tmp_path: Path,
) -> None:
    col_a = _collection(tmp_path, folder="db_a", name="shared_name")
    col_b = _collection(tmp_path, folder="db_b", name="shared_name")
    idx_a = ChromaBm25Index(col_a, "whitespace")
    idx_b = ChromaBm25Index(col_b, "whitespace")

    idx_a.add(
        [
            _chunk("doc-1", 0, "alpha from database a"),
            _chunk("doc-1", 1, "filler one"),
            _chunk("doc-1", 2, "filler two"),
        ],
        [[1.0], [0.1], [0.2]],
    )
    idx_b.add(
        [
            _chunk("doc-1", 0, "beta from database b"),
            _chunk("doc-1", 1, "filler one"),
            _chunk("doc-1", 2, "filler two"),
        ],
        [[1.0], [0.1], [0.2]],
    )

    assert [r["text"] for r in _kw(idx_a, "alpha", 5, "doc-1")] == ["alpha from database a"]
    assert _kw(idx_a, "beta", 5, "doc-1") == []
    assert [r["text"] for r in _kw(idx_b, "beta", 5, "doc-1")] == ["beta from database b"]
    assert _kw(idx_b, "alpha", 5, "doc-1") == []


def test_tokenizer_modes_and_document_vs_all_scopes_never_share_entries(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    ws = ChromaBm25Index(collection, "whitespace")
    norm = ChromaBm25Index(collection, "normalized")
    ws.add(
        [
            _chunk("d1", 0, "Revenue?"),
            _chunk("d1", 1, "cost fell"),
            _chunk("d1", 2, "profit rose"),
            _chunk("d2", 0, "Revenue?"),
            _chunk("d2", 1, "supply chain"),
        ],
        [[1.0], [0.2], [0.3], [0.5], [0.4]],
    )

    assert _kw(ws, "revenue", 5, "d1") == []
    assert [r["document_id"] for r in _kw(norm, "revenue", 5, "d1")] == ["d1"]
    assert len(_kw(norm, "revenue", 5, None)) == 2


def test_add_during_inflight_build_does_not_store_stale_entry() -> None:
    build_started = threading.Event()
    allow_finish = threading.Event()
    docs = ["alpha first", "filler one", "filler two"]
    metas = [
        {"document_id": "d1", "filename": "doc.pdf", "page": 1, "chunk_id": i} for i in range(3)
    ]

    collection = Mock()
    collection.count.side_effect = lambda: len(docs)

    def get_docs(**kwargs):
        snapshot = {"documents": list(docs), "metadatas": list(metas)}
        if not build_started.is_set():
            build_started.set()
            assert allow_finish.wait(timeout=5)
        return snapshot

    def add_docs(**kwargs):
        docs.extend(kwargs["documents"])
        metas.extend(kwargs["metadatas"])

    collection.get.side_effect = get_docs
    collection.add.side_effect = add_docs

    index = ChromaBm25Index(collection, "whitespace")
    outcome: list[object] = []

    def run_search() -> None:
        try:
            outcome.append(_kw(index, "alpha", 5, "d1"))
        except BaseException as exc:  # pragma: no cover - surfaced below
            outcome.append(exc)

    thread = threading.Thread(target=run_search)
    thread.start()
    assert build_started.wait(timeout=5)

    index.add([_chunk("d1", 3, "omega second")], [[0.5]])
    allow_finish.set()
    thread.join(timeout=5)

    assert len(outcome) == 1 and not isinstance(outcome[0], BaseException)
    assert [r["chunk_id"] for r in outcome[0]] == [0]  # type: ignore[union-attr]
    # Stale build must not be cached; next search must see omega.
    assert [r["chunk_id"] for r in _kw(index, "omega", 5, "d1")] == [3]


def test_delete_during_inflight_build_does_not_store_stale_entry() -> None:
    build_started = threading.Event()
    allow_finish = threading.Event()
    rows = [
        ("alpha first", {"document_id": "d1", "filename": "doc.pdf", "page": 1, "chunk_id": 0}),
        ("filler one", {"document_id": "d1", "filename": "doc.pdf", "page": 1, "chunk_id": 1}),
        ("filler two", {"document_id": "d1", "filename": "doc.pdf", "page": 1, "chunk_id": 2}),
    ]

    collection = Mock()
    collection.count.side_effect = lambda: len(rows)

    def get_docs(**kwargs):
        snapshot = {
            "documents": [text for text, _ in rows],
            "metadatas": [meta for _, meta in rows],
        }
        if not build_started.is_set():
            build_started.set()
            assert allow_finish.wait(timeout=5)
        return snapshot

    def delete_docs(**kwargs):
        target = kwargs["where"]["document_id"]
        rows[:] = [(text, meta) for text, meta in rows if meta["document_id"] != target]

    collection.get.side_effect = get_docs
    collection.delete.side_effect = delete_docs

    index = ChromaBm25Index(collection, "whitespace")
    outcome: list[object] = []

    def run_search() -> None:
        try:
            outcome.append(_kw(index, "alpha", 5, "d1"))
        except BaseException as exc:  # pragma: no cover - surfaced below
            outcome.append(exc)

    thread = threading.Thread(target=run_search)
    thread.start()
    assert build_started.wait(timeout=5)

    index.delete("d1")
    allow_finish.set()
    thread.join(timeout=5)

    assert len(outcome) == 1 and not isinstance(outcome[0], BaseException)
    assert [r["document_id"] for r in outcome[0]] == ["d1"]  # type: ignore[union-attr]
    # Stale pre-delete build must not be cached.
    assert _kw(index, "alpha", 5, "d1") == []


def test_caller_mutating_returned_candidate_does_not_alter_cache(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "alpha evidence"),
            _chunk("d1", 1, "filler one"),
            _chunk("d1", 2, "filler two"),
        ],
        [[1.0], [0.2], [0.3]],
    )

    first = _kw(index, "alpha", 5, "d1")
    first[0]["text"] = "mutated"
    first[0]["score"] = 0.0

    second = _kw(index, "alpha", 5, "d1")
    assert second[0]["text"] == "alpha evidence"
    assert second[0]["score"] > 0.0

    # Also verify through search() fusion path.
    result = asyncio.run(
        search(
            "alpha",
            5,
            _SCOPE,
            RetrievalConfig(dense=False, rerank=False),
            ChromaBm25Index(index.collection, index.tokenizer, document_id="d1"),
        )
    )
    assert result.items[0]["text"] == "alpha evidence"


def test_empty_document_id_uses_all_documents_scope_and_refreshes_on_add(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "alpha one"),
            _chunk("d1", 1, "filler two"),
            _chunk("d1", 2, "filler three"),
        ],
        [[1.0], [0.2], [0.3]],
    )
    assert [r["document_id"] for r in _kw(index, "alpha", 5, "")] == ["d1"]
    _kw(index, "alpha", 5, None)
    assert bm25_cache_module.cache_size() == 1

    index.add([_chunk("d2", 0, "omega added")], [[0.5]])
    assert [r["document_id"] for r in _kw(index, "omega", 5, "")] == ["d2"]


def test_expected_count_uses_rows_read_not_subsequent_collection_count() -> None:
    collection = Mock()
    collection.get.return_value = {
        "documents": ["alpha first", "filler one", "filler two"],
        "metadatas": [
            {"document_id": "d1", "filename": "doc.pdf", "page": 1, "chunk_id": i} for i in range(3)
        ],
    }
    # Simulate another writer adding a row after get() returns 3 rows.
    collection.count.return_value = 4

    index = ChromaBm25Index(collection, "whitespace")
    _kw(index, "alpha", 5, None)
    _kw(index, "alpha", 5, None)
    assert collection.get.call_count == 2


def test_failed_add_or_delete_still_invalidates_cache(tmp_path: Path) -> None:
    collection = _collection(tmp_path)
    index = ChromaBm25Index(collection, "whitespace")
    index.add(
        [
            _chunk("d1", 0, "alpha one"),
            _chunk("d1", 1, "filler two"),
            _chunk("d1", 2, "filler three"),
        ],
        [[1.0], [0.2], [0.3]],
    )
    _kw(index, "alpha", 5, "d1")
    assert bm25_cache_module.cache_size() == 1

    with (
        patch.object(collection, "delete", side_effect=RuntimeError("db error")),
        pytest.raises(RuntimeError, match="db error"),
    ):
        index.delete("d1")
    assert bm25_cache_module.cache_size() == 0

    _kw(index, "alpha", 5, "d1")
    assert bm25_cache_module.cache_size() == 1
    with (
        patch.object(collection, "add", side_effect=RuntimeError("db add error")),
        pytest.raises(RuntimeError, match="db add error"),
    ):
        index.add([_chunk("d1", 3, "omega")], [[0.5]])
    assert bm25_cache_module.cache_size() == 0
