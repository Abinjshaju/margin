from __future__ import annotations

import asyncio
from uuid import UUID

from evals.search.store import MemoryIndex
from margin.scope import LibraryScope, SearchScope
from margin.services import generation, retrieval
from margin.services.records import Candidate

DOC_A = "00000000-0000-0000-0000-00000000000a"
DOC_B = "00000000-0000-0000-0000-00000000000b"
LIBRARY = LibraryScope(library_id=UUID(int=0))
SCOPE = SearchScope(library=LIBRARY, document_ids=(UUID(DOC_A),))


def _passage(document_id: str, position: int, page: int, text: str) -> Candidate:
    return {
        "document": f"{document_id[-1]}.pdf",
        "document_id": document_id,
        "version_id": document_id,
        "source_url": None,
        "page": page,
        "chunk_id": position,
        "score": 0.0,
        "text": text,
    }


def test_default_retrieve_plans_searches_in_steps_and_expands_within_document_scope(
    monkeypatch, tokenizer
) -> None:
    del tokenizer
    index = MemoryIndex()
    # 28 chunks in document A (> candidate_k=25):
    # - chunk 0 (page 1) matches "Alpha?"
    # - chunks 1..25 (page 1) fill top-25 for "Alpha?" and outrank chunk 26
    # - chunk 26 (page 2) is an unranked neighbour only reachable by expansion around chunk 27
    # - chunk 27 (page 3) matches only the planned query "widget_xyz"
    chunks = [
        _passage(DOC_A, 0, 1, "Alpha overview header"),
        *[_passage(DOC_A, i, 1, f"Filler topic {i}") for i in range(1, 26)],
        _passage(DOC_A, 26, 2, "Neighbouring appendix text"),
        _passage(DOC_A, 27, 3, "Detailed widget_xyz specification"),
        _passage(DOC_B, 0, 1, "Beta secret widget_xyz"),
    ]
    embeddings = (
        [[1.0, 0.0]] + [[0.6, 0.6] for _ in range(1, 26)] + [[0.0, 0.1], [0.0, 1.0], [0.0, 1.0]]
    )
    index.add(chunks, embeddings)

    plan_calls: list[str] = []
    searched: list[str] = []

    async def fake_plan(question: str) -> list[str]:
        plan_calls.append(question)
        return ["widget_xyz"]

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        del kind
        searched.extend(texts)
        return [[0.0, 1.0] if "widget_xyz" in t else [1.0, 0.0] for t in texts]

    monkeypatch.setattr(retrieval, "plan_searches", fake_plan)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)

    result = asyncio.run(
        retrieval.retrieve(
            "Alpha?",
            SCOPE,
            index,
            k=2,
            use_reranker=False,
        )
    )
    assert plan_calls == ["Alpha?"]
    # Expansion alone can reach chunk 27, so check that each query really was searched.
    assert sorted(searched) == ["Alpha?", "widget_xyz"]
    assert "planning" in result.timings_ms
    assert all(item["document_id"] == DOC_A for item in result.items)

    combined = "\n".join(item["text"] for item in result.items)
    pages = [item["page"] for item in result.items]
    assert "Detailed widget_xyz specification" in combined
    assert 3 in pages
    # Fails if expand is skipped: chunk 26 (page 2) is unranked and only added by expansion.
    assert "Neighbouring appendix text" in combined
    assert 2 in pages

    messages, citations = generation.build_grounded_messages("Alpha?", result.items)
    user_prompt = str(messages[1]["content"])
    for idx, src in enumerate(result.items, start=1):
        assert f"[{idx}] (File: {src['document']}, Page: {src['page']})" in user_prompt
    assert [(c.source_id, c.page) for c in citations] == [
        (idx, src["page"]) for idx, src in enumerate(result.items, start=1)
    ]


def test_default_retrieve_planning_failure_still_answers_with_plain_search(
    monkeypatch, tokenizer
) -> None:
    del tokenizer
    index = MemoryIndex()
    index.add([_passage(DOC_A, 0, 1, "Alpha text")], [[1.0, 0.0]])

    async def empty_plan(_question: str) -> list[str]:
        return []

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        del kind
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(retrieval, "plan_searches", empty_plan)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)

    result = asyncio.run(
        retrieval.retrieve(
            "Alpha?",
            SCOPE,
            index,
            use_reranker=False,
        )
    )
    assert len(result.items) == 1
    assert result.items[0]["text"] == "Alpha text"


def test_default_retrieve_no_planning_call_on_empty_index(monkeypatch) -> None:

    async def fail_plan(_question: str) -> list[str]:
        raise AssertionError("plan_searches must not be called on empty index")

    monkeypatch.setattr(retrieval, "plan_searches", fail_plan)

    result = asyncio.run(
        retrieval.retrieve(
            "Anything?",
            SearchScope(library=LIBRARY),
            MemoryIndex(),
        )
    )
    assert result.items == []
    assert result.timings_ms["planning"] == 0.0
