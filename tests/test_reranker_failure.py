import asyncio
import json
import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

from evals.chroma import app as chroma_app
from margin.scope import LibraryScope, SearchScope
from margin.services import generation, retrieval
from margin.services.records import Candidate
from margin.services.search import RetrievalConfig, SearchResult, reranking, search
from margin.services.search.fusion import reciprocal_rank_fusion


def candidate(chunk_id: int) -> Candidate:
    return {
        "text": f"Private document passage {chunk_id}",
        "document": "report.pdf",
        "document_id": "doc-1",
        "version_id": "doc-1",
        "source_url": None,
        "page": chunk_id + 1,
        "chunk_id": chunk_id,
        "score": 0.8,
    }


def run_search(candidates: list[Candidate], enabled: bool = True) -> SearchResult:
    scope = SearchScope(
        library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000"))
    )
    index = SimpleNamespace(
        has_passages=AsyncMock(return_value=bool(candidates)),
        dense_search=AsyncMock(return_value=candidates),
        keyword_search=AsyncMock(return_value=[]),
    )
    config = replace(RetrievalConfig.baseline(), rerank=enabled)
    return asyncio.run(search("Private user question", 5, scope, config, index, [0.1]))


@pytest.mark.parametrize("failure_point", ["load", "score"])
def test_failure_preserves_fused_order_and_logs_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure_point: str
) -> None:
    failure = RuntimeError("Ranker unavailable")
    ranker = Mock(rerank=Mock(side_effect=failure))
    factory = Mock(side_effect=failure) if failure_point == "load" else Mock(return_value=ranker)
    monkeypatch.setattr(reranking, "get_flashrank_ranker", factory)
    candidates = [candidate(2), candidate(0)]
    with caplog.at_level(logging.WARNING):
        result = run_search(candidates)
    assert result.items == reciprocal_rank_fusion(candidates, [])
    assert result.reranked is False
    assert len(caplog.records) == 1
    warning = caplog.records[0]
    assert warning.name == "margin.services.search.reranking"
    assert warning.levelno == logging.WARNING
    assert warning.exc_info is not None and warning.exc_info[1] is failure
    assert "Private user question" not in caplog.text
    assert all(item["text"] not in caplog.text for item in candidates)


def test_success_reports_true_without_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def rerank(request):
        return [{**passage, "score": 0.987654} for passage in reversed(request.passages)]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    result = run_search([candidate(2), candidate(0)])
    assert result.reranked is True
    assert [item["chunk_id"] for item in result.items] == [0, 2]
    assert all(item["score"] == 0.9877 for item in result.items)
    assert not caplog.records


@pytest.mark.parametrize("count,enabled", [(1, True), (2, False), (0, True)])
def test_unneeded_reranking_reports_none_without_loading_or_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    count: int,
    enabled: bool,
) -> None:
    factory = Mock(side_effect=AssertionError("Ranker must not load"))
    monkeypatch.setattr(reranking, "get_flashrank_ranker", factory)
    result = run_search([candidate(index) for index in range(count)], enabled)
    assert result.reranked is None
    assert not caplog.records
    factory.assert_not_called()


def test_retrieve_exposes_search_result_and_keeps_request_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = SearchResult([candidate(0)], False, {"total": 1.0})
    search_mock = AsyncMock(return_value=expected)
    monkeypatch.setattr(retrieval, "search", search_mock)
    monkeypatch.setattr(chroma_app, "get_chroma_collection", Mock())
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls.baseline()),
    )
    scope, index = chroma_app.scope_and_index_for_document("doc-1", "whitespace")
    result = asyncio.run(retrieval.retrieve("question", scope, index, k=3, use_reranker=False))
    assert result is expected
    arguments = search_mock.call_args.args
    assert arguments[:3] == ("question", 3, scope)
    assert arguments[3].rerank is False


def test_retrieve_context_returns_only_retrieve_items(monkeypatch: pytest.MonkeyPatch) -> None:
    result = SearchResult([candidate(0)], False, {})
    retrieve_mock = AsyncMock(return_value=result)
    monkeypatch.setattr(chroma_app, "retrieve", retrieve_mock)
    monkeypatch.setattr(chroma_app, "get_chroma_collection", Mock())
    assert asyncio.run(chroma_app.retrieve_context("question", 3, "doc-1", False)) is result.items
    assert retrieve_mock.await_args is not None
    assert retrieve_mock.await_args.args[0] == "question"
    assert retrieve_mock.await_args.kwargs == {"k": 3, "use_reranker": False}


def parse_events(response: str) -> list[tuple[str, object]]:
    return [
        (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: ")))
        for block in response.strip().split("\n\n")
        if (lines := block.splitlines())
    ]


def test_stream_without_context_reports_null_status_without_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock(side_effect=AssertionError("No context must not call a model"))
    monkeypatch.setattr(generation, "get_client", model)

    async def collect() -> str:
        stream = generation.generate_grounded_stream("question", [], reranked=None)
        return "".join([event async for event in stream])

    events = parse_events(asyncio.run(collect()))
    assert [name for name, _ in events] == ["retrieval", "citations", "delta", "done"]
    assert events[0][1] == {"reranked": None}
    assert events[1][1] == []
    assert events[2][1] == {"text": generation.NO_CONTEXT_ANSWER}
    model.assert_not_called()


def test_stream_generator_emits_explicit_status_before_resolving_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock(side_effect=AssertionError("Metadata must precede model access"))
    monkeypatch.setattr(generation, "get_client", model)

    async def first_event() -> str:
        stream = generation.generate_grounded_stream("question", [candidate(0)], reranked=False)
        try:
            return await anext(stream)
        finally:
            await stream.aclose()

    assert parse_events(asyncio.run(first_event())) == [("retrieval", {"reranked": False})]
    model.assert_not_called()
