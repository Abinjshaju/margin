from __future__ import annotations

import asyncio

import chromadb
from fastapi.testclient import TestClient

from margin.main import app
from margin.services import generation, retrieval
from margin.services.records import IndexedChunk
from margin.services.search.config import RetrievalConfig
from margin.services.search.index import ChromaBm25Index
from margin.services.search.pipeline import SearchResult


def test_default_retrieve_plans_searches_in_steps_and_expands_within_document_scope(
    tmp_path, monkeypatch, tokenizer
) -> None:
    del tokenizer
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="default_pipeline_scope")
    index = ChromaBm25Index(collection, tokenizer="whitespace")
    # 28 chunks in doc-a (> candidate_k=25):
    # - chunk 0 (page 1) matches "Alpha?"
    # - chunks 1..25 (page 1) fill top-25 for "Alpha?" and outrank chunk 26
    # - chunk 26 (page 2) is an unranked neighbour only reachable by expansion around chunk 27
    # - chunk 27 (page 3) matches only the planned query "widget_xyz"
    chunks: list[IndexedChunk] = [
        {
            "document_id": "doc-a",
            "filename": "a.pdf",
            "page": 1,
            "chunk_id": 0,
            "text": "Alpha overview header",
        },
        *[
            {
                "document_id": "doc-a",
                "filename": "a.pdf",
                "page": 1,
                "chunk_id": i,
                "text": f"Filler topic {i}",
            }
            for i in range(1, 26)
        ],
        {
            "document_id": "doc-a",
            "filename": "a.pdf",
            "page": 2,
            "chunk_id": 26,
            "text": "Neighbouring appendix text",
        },
        {
            "document_id": "doc-a",
            "filename": "a.pdf",
            "page": 3,
            "chunk_id": 27,
            "text": "Detailed widget_xyz specification",
        },
        {
            "document_id": "doc-b",
            "filename": "b.pdf",
            "page": 1,
            "chunk_id": 0,
            "text": "Beta secret widget_xyz",
        },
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

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(retrieval, "plan_searches", fake_plan)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)

    result = asyncio.run(
        retrieval.retrieve(
            "Alpha?",
            *retrieval.scope_and_index_for_document("doc-a", "whitespace"),
            k=2,
            use_reranker=False,
        )
    )
    assert plan_calls == ["Alpha?"]
    # Expansion alone can reach chunk 27, so check that each query really was searched.
    assert sorted(searched) == ["Alpha?", "widget_xyz"]
    assert "planning" in result.timings_ms
    assert all(item["document_id"] == "doc-a" for item in result.items)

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
    tmp_path, monkeypatch, tokenizer
) -> None:
    del tokenizer
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="default_pipeline_fallback")
    index = ChromaBm25Index(collection, tokenizer="whitespace")
    index.add(
        [
            {
                "document_id": "doc-a",
                "filename": "a.pdf",
                "page": 1,
                "chunk_id": 0,
                "text": "Alpha text",
            }
        ],
        [[1.0, 0.0]],
    )

    async def empty_plan(_question: str) -> list[str]:
        return []

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        del kind
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(retrieval, "plan_searches", empty_plan)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)

    result = asyncio.run(
        retrieval.retrieve(
            "Alpha?",
            *retrieval.scope_and_index_for_document("doc-a", "whitespace"),
            use_reranker=False,
        )
    )
    assert len(result.items) == 1
    assert result.items[0]["text"] == "Alpha text"


def test_default_retrieve_no_planning_call_on_empty_index(tmp_path, monkeypatch) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="default_pipeline_empty")

    async def fail_plan(_question: str) -> list[str]:
        raise AssertionError("plan_searches must not be called on empty index")

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(retrieval, "plan_searches", fail_plan)

    result = asyncio.run(
        retrieval.retrieve(
            "Anything?",
            *retrieval.scope_and_index_for_document(None, "whitespace"),
        )
    )
    assert result.items == []
    assert result.timings_ms["planning"] == 0.0


def test_chat_and_chat_stream_without_k_use_default_passages_8(monkeypatch) -> None:
    seen_k: list[int] = []

    async def fake_retrieve(
        question: str,
        scope,
        index,
        k: int = retrieval.DEFAULT_PASSAGES,
        use_reranker=True,
    ):
        del question, scope, index, use_reranker
        seen_k.append(k)
        return SearchResult(
            items=[
                {
                    "document": "a.pdf",
                    "document_id": "doc-a",
                    "version_id": "doc-a",
                    "source_url": None,
                    "page": 1,
                    "chunk_id": 0,
                    "score": 0.9,
                    "text": "Evidence",
                }
            ],
            reranked=True,
            timings_ms={"total": 1.0},
        )

    async def fake_answer(_q, citations_in):
        del citations_in
        return "Answer [1]", []

    async def fake_stream(_q, _items, reranked=True):
        del reranked
        yield "event: done\ndata: {}\n\n"

    monkeypatch.setattr("margin.routes.chat.retrieve", fake_retrieve)
    monkeypatch.setattr("margin.routes.chat.generate_grounded_answer", fake_answer)
    monkeypatch.setattr("margin.routes.chat.generate_grounded_stream", fake_stream)

    assert retrieval.DEFAULT_PASSAGES == 8
    assert RetrievalConfig.app_default().expand is True
    assert RetrievalConfig.app_default().steps is True

    client = TestClient(app)
    res_chat = client.post("/chat", json={"question": "What?"})
    assert res_chat.status_code == 200
    res_stream = client.post("/chat/stream", json={"question": "What?"})
    assert res_stream.status_code == 200
    assert seen_k == [8, 8]
