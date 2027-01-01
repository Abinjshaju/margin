import asyncio
import json
import logging
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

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
        [passage] = request.passages
        return [{**passage, "score": 0.987654 if passage["text"].endswith(" 0") else 0.5}]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    result = run_search([candidate(2), candidate(0)])
    assert result.reranked is True
    assert [item["chunk_id"] for item in result.items] == [0, 2]
    assert [item["score"] for item in result.items] == [0.9877, 0.5]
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
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls.baseline()),
    )
    scope, index = SearchScope(library=LibraryScope(library_id=UUID(int=1))), Mock()
    result = asyncio.run(retrieval.retrieve("question", scope, index, k=3, use_reranker=False))
    assert result is expected
    arguments = search_mock.call_args.args
    assert arguments[:3] == ("question", 3, scope) and arguments[4] is index
    assert arguments[3].rerank is False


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
    assert events[0][1] == {"reranked": None, "keyword_only": False}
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

    assert parse_events(asyncio.run(first_event())) == [
        ("retrieval", {"reranked": False, "keyword_only": False})
    ]
    model.assert_not_called()


def test_the_reranker_library_starts_with_telemetry_off() -> None:
    program = (
        "import os, sys, margin.main, margin.services.ranker\n"
        "assert 'onnxruntime' not in sys.modules\n"
        "print(os.environ['ORT_DISABLE_TELEMETRY'])"
    )
    environment = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    done = subprocess.run(
        [sys.executable, "-c", program], env=environment, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "1"
