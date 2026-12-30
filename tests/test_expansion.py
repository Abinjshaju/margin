from __future__ import annotations

import asyncio
from uuid import UUID

import chromadb
import pytest

from margin.scope import LibraryScope, SearchScope
from margin.services import generation, retrieval
from margin.services.records import Candidate, IndexedChunk
from margin.services.search.config import RetrievalConfig
from margin.services.search.expansion import expand_matches
from margin.services.search.index import ChromaBm25Index

_SCOPE = SearchScope(library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000")))


def _cand(
    doc_id: str,
    chunk_id: int,
    text: str,
    *,
    page: int = 1,
    score: float = 0.5,
    document: str = "doc.pdf",
) -> Candidate:
    return {
        "document": document,
        "document_id": doc_id,
        "version_id": doc_id,
        "source_url": None,
        "page": page,
        "chunk_id": chunk_id,
        "score": score,
        "text": text,
    }


class _FakeSearchIndex:
    def __init__(self, chunks_by_doc: dict[str, list[Candidate]]) -> None:
        self.chunks_by_doc = chunks_by_doc
        self.reads: list[str] = []

    async def has_passages(self, scope: SearchScope) -> bool:
        del scope
        return any(self.chunks_by_doc.values())

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        del scope, question, limit
        return []

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        del scope, vector, limit
        return []

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        del scope
        self.reads.append(version_id)
        return [item.copy() for item in self.chunks_by_doc.get(version_id, [])]


def test_retrieval_config_expand_defaults() -> None:
    assert RetrievalConfig().expand is False
    assert RetrievalConfig.baseline().expand is False
    assert RetrievalConfig.app_default().expand is True


def test_short_document_sent_whole_in_one_source(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "First paragraph."),
        _cand("d1", 1, "Middle match."),
        _cand("d1", 2, "Last paragraph."),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [_cand("d1", 1, "Middle match.", score=0.9)]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert len(sources) == 1
    assert sources[0]["page"] == 1
    assert sources[0]["chunk_id"] == 1
    assert sources[0]["score"] == 0.9
    assert "First paragraph." in sources[0]["text"]
    assert "Middle match." in sources[0]["text"]
    assert "Last paragraph." in sources[0]["text"]


def test_long_document_windowed_around_middle_match(tokenizer) -> None:
    del tokenizer
    chunks = [_cand("d1", i, " ".join([f"w{i}"] * 120)) for i in range(5)]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [_cand("d1", 2, chunks[2]["text"], score=0.8)]

    # Budget fits chunk 2 + chunk 1 (nearest tie: previous before next) + chunk 3 (~360 tokens),
    # and stops before adding chunk 0 or chunk 4 (~480+ tokens).
    sources = asyncio.run(
        expand_matches(matches, _SCOPE, index, fits=lambda _s: True, region_tokens=400)
    )
    assert len(sources) == 1
    text = sources[0]["text"]
    assert "w1" in text and "w2" in text and "w3" in text
    assert "w0" not in text and "w4" not in text


def test_region_crossing_pages_gives_one_source_per_page_with_1_indexed_pages(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "Page one text.", page=1),
        _cand("d1", 1, "Page two match.", page=2),
        _cand("d1", 2, "Page three text.", page=3),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [_cand("d1", 1, "Page two match.", page=2, score=0.77)]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert [s["page"] for s in sources] == [1, 2, 3]
    assert sources[0]["chunk_id"] == 0 and sources[0]["score"] == 0.77
    assert sources[1]["chunk_id"] == 1 and sources[1]["score"] == 0.77
    assert sources[2]["chunk_id"] == 2 and sources[2]["score"] == 0.77


def test_two_matches_in_one_region_give_no_duplicate_and_read_once(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "Chunk zero."),
        _cand("d1", 1, "Chunk one."),
        _cand("d1", 2, "Chunk two."),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [
        _cand("d1", 0, "Chunk zero.", score=0.9),
        _cand("d1", 2, "Chunk two.", score=0.8),
    ]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert len(sources) == 1
    assert index.reads == ["d1"]
    assert sources[0]["text"].count("Chunk two.") == 1


def test_overlap_text_removed_once(tokenizer) -> None:
    del tokenizer
    shared = "shared overlap text 12345"  # 25 chars (>= 20)
    chunks = [
        _cand("d1", 0, f"alpha {shared}"),
        _cand("d1", 1, f"{shared} omega"),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [_cand("d1", 0, f"alpha {shared}", score=0.9)]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert len(sources) == 1
    assert sources[0]["text"] == f"alpha {shared} omega"


def test_short_coincidence_and_no_overlap_join_with_blank_line(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "the end"),
        _cand("d1", 1, "data follows"),
        _cand("d1", 2, "unrelated paragraph"),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [_cand("d1", 0, "the end", score=0.9)]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert len(sources) == 1
    assert sources[0]["text"] == "the end\n\ndata follows\n\nunrelated paragraph"


def test_five_matches_in_one_short_doc_still_yields_max_matches_regions(
    monkeypatch, tokenizer
) -> None:
    del tokenizer
    doc0_chunks = [_cand("d0", i, f"d0 chunk {i}", score=0.95 - i * 0.01) for i in range(5)]
    other_chunks = {
        f"d{j}": [_cand(f"d{j}", 0, f"d{j} only chunk", score=0.5 - j * 0.01)] for j in range(1, 5)
    }
    index = _FakeSearchIndex({"d0": doc0_chunks, **other_chunks})
    all_matches = doc0_chunks + [other_chunks[f"d{j}"][0] for j in range(1, 5)]

    seen_k: list[int] = []

    async def fake_search(question, k, scope, config, idx):
        del question, scope, config, idx
        seen_k.append(k)
        from margin.services.search.pipeline import SearchResult

        return SearchResult(items=all_matches[:k], reranked=True, timings_ms={"total": 1.0})

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: object())
    monkeypatch.setattr(retrieval, "ChromaBm25Index", lambda *_a, **_kw: index)
    monkeypatch.setattr(retrieval, "search", fake_search)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls(expand=True)),
    )

    result = asyncio.run(retrieval.retrieve("Question?", _SCOPE, index, k=3))
    assert seen_k == [25]
    assert [s["document_id"] for s in result.items] == ["d0", "d1", "d2"]


def test_region_cap_stops_at_eight_matches(tokenizer) -> None:
    del tokenizer
    chunks_by_doc = {f"d{i}": [_cand(f"d{i}", 0, f"Doc {i} text.")] for i in range(10)}
    index = _FakeSearchIndex(chunks_by_doc)
    matches = [_cand(f"d{i}", 0, f"Doc {i} text.", score=1.0 - i * 0.05) for i in range(10)]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert len(sources) == 8
    assert [s["document_id"] for s in sources] == [f"d{i}" for i in range(8)]


def test_prompt_budget_shrink_and_stop_always_returns_first_match(tokenizer) -> None:
    del tokenizer
    chunks_by_doc = {
        "d0": [_cand("d0", 0, "d0 full"), _cand("d0", 1, "d0 match")],
        "d1": [_cand("d1", 0, "d1 extra"), _cand("d1", 1, "d1 match")],
        "d2": [_cand("d2", 0, "d2 match")],
    }
    index = _FakeSearchIndex(chunks_by_doc)
    matches = [
        _cand("d0", 1, "d0 match", score=0.9),
        _cand("d1", 1, "d1 match", score=0.8),
        _cand("d2", 0, "d2 match", score=0.7),
    ]

    # Case 1: even shrunk first match does not fit -> first match is still returned, then stops.
    first_only = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: False))
    assert len(first_only) == 1
    assert first_only[0]["document_id"] == "d0"
    assert first_only[0]["text"] == "d0 match"

    # Case 2: d0 fits whole; d1 full doesn't fit, d1 shrunk fits; d2 doesn't fit -> stops at d1.
    def selective_fits(sources: list[Candidate]) -> bool:
        texts = " ".join(s["text"] for s in sources)
        return not ("d1 extra" in texts or "d2 match" in texts)

    selected = asyncio.run(expand_matches(matches, _SCOPE, index, fits=selective_fits))
    assert [s["document_id"] for s in selected] == ["d0", "d1"]
    assert selected[1]["text"] == "d1 match"


def test_one_document_scope_never_reads_another_document(tmp_path) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="doc_chunks_scope_test")
    index = ChromaBm25Index(collection, tokenizer="whitespace")
    chunks: list[IndexedChunk] = [
        {"document_id": "doc-a", "filename": "a.pdf", "page": 1, "chunk_id": 2, "text": "A2"},
        {"document_id": "doc-a", "filename": "a.pdf", "page": 1, "chunk_id": 0, "text": "A0"},
        {"document_id": "doc-b", "filename": "b.pdf", "page": 1, "chunk_id": 0, "text": "B0"},
    ]
    index.add(chunks, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    got = asyncio.run(index.document_chunks(_SCOPE, "doc-a"))
    assert [c["chunk_id"] for c in got] == [0, 2]
    assert all(c["document_id"] == "doc-a" for c in got)


def test_citation_numbers_equal_source_order(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "Page 1 fact.", page=1),
        _cand("d1", 1, "Page 2 fact.", page=2),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    sources = asyncio.run(
        expand_matches(
            [_cand("d1", 0, "Page 1 fact.", page=1, score=0.9)],
            _SCOPE,
            index,
            fits=lambda _s: True,
        )
    )
    messages, citations = generation.build_grounded_messages("What happened?", sources)
    user_text = str(messages[1]["content"])
    assert "[1] (File: doc.pdf, Page: 1)" in user_text
    assert "[2] (File: doc.pdf, Page: 2)" in user_text
    assert [c.source_id for c in citations] == [1, 2]
    assert [c.page for c in citations] == [1, 2]


def test_expand_off_unchanged(monkeypatch) -> None:
    called = False

    def fail_expand(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("expand_matches should not be called when expand is False")

    expected = [_cand("d1", 0, "Original chunk.", score=0.9)]

    async def fake_search(*_args, **_kwargs):
        from margin.services.search.pipeline import SearchResult

        return SearchResult(items=expected, reranked=True, timings_ms={"total": 1.0})

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: object())
    monkeypatch.setattr(retrieval, "ChromaBm25Index", lambda *_a, **_kw: object())
    monkeypatch.setattr(retrieval, "search", fake_search)
    monkeypatch.setattr(retrieval, "expand_matches", fail_expand, raising=False)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls(expand=False, steps=False)),
    )

    result = asyncio.run(retrieval.retrieve("Question?", _SCOPE, _FakeSearchIndex({}), k=5))
    assert not called
    assert result.items == expected


@pytest.mark.parametrize("bad_value", ["0", "-5", "abc", ""])
def test_invalid_margin_prompt_tokens(monkeypatch, bad_value: str) -> None:
    monkeypatch.setenv("MARGIN_PROMPT_TOKENS", bad_value)
    with pytest.raises(ValueError, match="MARGIN_PROMPT_TOKENS"):
        generation.get_prompt_token_budget()


def test_valid_and_default_margin_prompt_tokens(monkeypatch) -> None:
    monkeypatch.delenv("MARGIN_PROMPT_TOKENS", raising=False)
    assert generation.PROMPT_TOKEN_BUDGET == 12_500
    assert generation.get_prompt_token_budget() == 12_500

    monkeypatch.setenv("MARGIN_PROMPT_TOKENS", "8000")
    assert generation.get_prompt_token_budget() == 8000


def test_adjacent_regions_drop_overlap_in_forward_and_reverse_order(tokenizer) -> None:
    del tokenizer
    shared = "0123456789_SHARED_OVERLAP"
    left_text = f"{' '.join(['left'] * 12)} unique start {shared}"
    right_text = f"{shared} right unique ending {' '.join(['end'] * 12)}"
    chunks = [
        _cand("d1", 0, left_text, page=1),
        _cand("d1", 1, right_text, page=1),
    ]
    index = _FakeSearchIndex({"d1": chunks})

    # Region cap allows each chunk individually (~20 tokens), but not both merged (~35 tokens).
    for matches in (
        [_cand("d1", 0, left_text, score=0.9), _cand("d1", 1, right_text, score=0.8)],
        [_cand("d1", 1, right_text, score=0.9), _cand("d1", 0, left_text, score=0.8)],
    ):
        sources = asyncio.run(
            expand_matches(matches, _SCOPE, index, fits=lambda _s: True, region_tokens=25)
        )
        assert len(sources) == 2
        combined = " ".join(s["text"] for s in sources)
        assert combined.count(shared) == 1
        assert "unique start" in combined
        assert "right unique ending" in combined


def test_expanded_page_uses_highest_ranked_included_match_metadata(tokenizer) -> None:
    del tokenizer
    chunks = [
        _cand("d1", 0, "Page 1 match.", page=1),
        _cand("d1", 1, "Page 2 neighbour.", page=2),
        _cand("d1", 2, "Page 2 match.", page=2),
    ]
    index = _FakeSearchIndex({"d1": chunks})
    matches = [
        _cand("d1", 0, "Page 1 match.", page=1, score=0.9),
        _cand("d1", 2, "Page 2 match.", page=2, score=0.8),
    ]

    sources = asyncio.run(expand_matches(matches, _SCOPE, index, fits=lambda _s: True))
    assert [s["page"] for s in sources] == [1, 2]
    assert sources[0]["chunk_id"] == 0 and sources[0]["score"] == 0.9
    assert sources[1]["chunk_id"] == 2 and sources[1]["score"] == 0.8


def test_match_already_covered_by_its_neighbours_uses_no_slot(tokenizer) -> None:
    del tokenizer
    alpha, beta, gamma, delta = (" ".join([word] * 8) for word in ("aaa", "bbb", "ccc", "ddd"))
    texts = [f"{alpha} {beta}", f"{beta} {gamma}", f"{gamma} {delta}"]
    chunks = [_cand("d1", number, text) for number, text in enumerate(texts)]
    other = _cand("d2", 0, "Useful evidence from another document.")
    index = _FakeSearchIndex({"d1": chunks, "d2": [other]})

    # A one-token region cap keeps the three neighbours apart.
    matches = [chunks[0], chunks[2], chunks[1], other]
    sources = asyncio.run(
        expand_matches(
            matches, _SCOPE, index, fits=lambda _sources: True, region_tokens=1, max_matches=3
        )
    )

    assert [source["document_id"] for source in sources] == ["d1", "d1", "d2"]
    assert all(source["text"] for source in sources)
