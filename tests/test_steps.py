from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from margin.services import planning, retrieval
from margin.services.providers import ModelEndpoint
from margin.services.records import Candidate, IndexedChunk
from margin.services.search.config import RetrievalConfig
from margin.services.search.pipeline import SearchResult
from margin.services.search.steps import search_in_steps


def _cand(doc_id: str, chunk_id: int, score: float, text: str = "txt") -> Candidate:
    return {
        "document": f"{doc_id}.pdf",
        "document_id": doc_id,
        "page": 1,
        "chunk_id": chunk_id,
        "score": score,
        "text": text,
    }


class _EmptyIndex:
    def add(self, chunks: list[IndexedChunk], embeddings: list[list[float]]) -> None:
        raise NotImplementedError

    def delete(self, document_id: str) -> None:
        raise NotImplementedError

    def count(self) -> int:
        return 0

    def keyword_search(self, question: str, limit: int, document_id: str | None) -> list[Candidate]:
        return []

    def dense_search(
        self, vector: list[float], limit: int, document_id: str | None
    ) -> list[Candidate]:
        return []

    def document_chunks(self, document_id: str) -> list[Candidate]:
        return []


def test_retrieval_config_steps_defaults_false() -> None:
    assert RetrievalConfig().steps is False
    assert RetrievalConfig.baseline().steps is False
    assert RetrievalConfig.app_default().steps is False


def test_plan_searches_parses_first_json_filters_and_sends_expected_params(monkeypatch) -> None:
    recorded_kwargs: list[dict] = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            recorded_kwargs.append(kwargs)
            too_long = "x" * 350
            content = (
                'Here is JSON:\n{"queries": ["alpha", "alpha", "What is alpha?", "", '
                f'"{too_long}", "beta", "gamma", "delta"]}}\nTrailing note.'
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(
        planning,
        "resolve_endpoint",
        lambda _job: ModelEndpoint("http://localhost:11434/v1", "k", "m"),
    )
    monkeypatch.setattr(planning, "get_client", lambda _ep: fake_client)
    monkeypatch.delenv("MARGIN_PLAN_REASONING_EFFORT", raising=False)

    queries = asyncio.run(planning.plan_searches("What is alpha?"))
    assert len(queries) == 4
    assert queries[0] == "alpha"
    assert len(queries[1]) == 300
    assert queries[2:] == ["beta", "gamma"]
    assert "What is alpha?" not in queries

    call = recorded_kwargs[0]
    assert call["temperature"] == 0
    assert call["seed"] == 1
    assert call["max_tokens"] == 400
    assert call["messages"][0]["content"] == planning.PLANNING_SYSTEM_PROMPT
    assert "reasoning_effort" not in call

    monkeypatch.setenv("MARGIN_PLAN_REASONING_EFFORT", "none")
    asyncio.run(planning.plan_searches("What is alpha?"))
    assert recorded_kwargs[1]["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    ("failure_mode", "expected_exc"),
    [
        ("no_key", "PlanningUnavailableError"),
        ("bad_json", "UnusablePlanError"),
        ("empty_queries", "UnusablePlanError"),
        ("no_choices", "UnusablePlanError"),
        ("timeout", "PlanningUnavailableError"),
        ("provider_error", "PlanningUnavailableError"),
    ],
)
def test_plan_searches_fallbacks_log_warning_without_question(
    monkeypatch, caplog, failure_mode: str, expected_exc: str
) -> None:
    secret_question = "UNIQUE_SECRET_QUESTION_TEXT_123"

    if failure_mode == "no_key":
        monkeypatch.setattr(
            planning,
            "resolve_endpoint",
            lambda _job: (_ for _ in ()).throw(HTTPException(status_code=500, detail="no key")),
        )
    else:
        monkeypatch.setattr(
            planning,
            "resolve_endpoint",
            lambda _job: ModelEndpoint("http://localhost:11434/v1", "k", "m"),
        )

        class _FailCompletions:
            async def create(self, **_kwargs):
                if failure_mode == "no_choices":
                    return SimpleNamespace(choices=[])
                if failure_mode == "bad_json":
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))]
                    )
                if failure_mode == "empty_queries":
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content='{"queries": ["", "  "]}')
                            )
                        ]
                    )
                if failure_mode == "timeout":
                    raise TimeoutError("timed out")
                raise RuntimeError("upstream error")

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FailCompletions()))
        monkeypatch.setattr(planning, "get_client", lambda _ep: fake_client)

    with caplog.at_level(logging.WARNING):
        got = asyncio.run(planning.plan_searches(secret_question))
    assert got == []
    assert len(caplog.records) == 1
    assert secret_question not in caplog.text

    exc_cls = getattr(planning, expected_exc)
    with pytest.raises(exc_cls):
        asyncio.run(planning.request_search_plan(secret_question))


def test_plan_searches_cancels_slow_provider_after_timeout(monkeypatch) -> None:
    cancelled = False

    class _SlowCompletions:
        async def create(self, **_kwargs):
            nonlocal cancelled
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled = True
                raise

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_SlowCompletions()))
    monkeypatch.setattr(
        planning,
        "resolve_endpoint",
        lambda _job: ModelEndpoint("http://localhost:11434/v1", "k", "m"),
    )
    monkeypatch.setattr(planning, "get_client", lambda _ep: fake_client)
    monkeypatch.setattr(planning, "PLAN_TIMEOUT_SECONDS", 0.05)

    got = asyncio.run(asyncio.wait_for(planning.plan_searches("slow question"), timeout=2.0))
    assert got == []
    assert cancelled is True

    cancelled = False
    with pytest.raises(planning.PlanningUnavailableError):
        asyncio.run(asyncio.wait_for(planning.request_search_plan("slow question"), timeout=2.0))
    assert cancelled is True


def test_search_in_steps_weights_ties_best_score_and_reranked(monkeypatch) -> None:
    calls: list[tuple[str, int, str | None]] = []

    async def fake_search(question, k, document_id, config, index, query_vector=None):
        del config, index, query_vector
        calls.append((question, k, document_id))
        if question == "orig":
            return SearchResult(
                items=[_cand("d1", 0, 0.5), _cand("d2", 0, 0.4)],
                reranked=True,
                timings_ms={
                    "embedding": 1.0,
                    "dense": 2.0,
                    "keyword": 3.0,
                    "fusion": 0.5,
                    "rerank": 4.0,
                    "total": 10.5,
                },
            )
        if question == "q1":
            return SearchResult(
                items=[_cand("d2", 0, 0.9), _cand("d3", 0, 0.8)],
                reranked=False,
                timings_ms={
                    "embedding": 1.0,
                    "dense": 1.0,
                    "keyword": 1.0,
                    "fusion": 0.5,
                    "rerank": 2.0,
                    "total": 5.5,
                },
            )
        return SearchResult(
            items=[_cand("d3", 0, 0.7), _cand("d4", 0, 0.6)],
            reranked=True,
            timings_ms={
                "embedding": 0.5,
                "dense": 0.5,
                "keyword": 0.5,
                "fusion": 0.5,
                "rerank": 1.0,
                "total": 3.0,
            },
        )

    monkeypatch.setattr("margin.services.search.steps.search", fake_search)
    config = RetrievalConfig(steps=True, candidate_k=25)
    result = asyncio.run(
        search_in_steps(
            "orig", ["q1", "q2"], k=3, document_id="scope-1", config=config, index=_EmptyIndex()
        )
    )

    # Every search ran with candidate_k=25 and document_id="scope-1"
    assert calls == [("orig", 25, "scope-1"), ("q1", 25, "scope-1"), ("q2", 25, "scope-1")]
    # Scores:
    # d2: 2/12 + 1/11 = 0.2576 (best rank 1 in q1 -> score 0.9)
    # d1: 2/11 = 0.1818 (score 0.5)
    # d3: 1/12 + 1/11 = 0.1742 (best rank 1 in q2 -> score 0.7)
    # d4: 1/12 = 0.0833
    assert [c["document_id"] for c in result.items] == ["d2", "d1", "d3"]
    assert result.items[0]["score"] == 0.9
    assert result.items[2]["score"] == 0.7
    assert result.reranked is False
    assert result.timings_ms["total"] == pytest.approx(19.0)


def test_search_in_steps_ties_preserve_first_seen_order_and_empty_equals_plain(
    monkeypatch,
) -> None:
    async def fake_search(question, k, document_id, config, index, query_vector=None):
        del k, document_id, config, index, query_vector
        if question == "orig":
            return SearchResult(items=[], reranked=True, timings_ms={"total": 1.0})
        if question == "q1":
            return SearchResult(
                items=[_cand("d1", 0, 0.8)], reranked=True, timings_ms={"total": 1.0}
            )
        return SearchResult(items=[_cand("d2", 0, 0.9)], reranked=True, timings_ms={"total": 1.0})

    monkeypatch.setattr("margin.services.search.steps.search", fake_search)
    tied = asyncio.run(
        search_in_steps(
            "orig",
            ["q1", "q2"],
            k=2,
            document_id=None,
            config=RetrievalConfig(),
            index=_EmptyIndex(),
        )
    )
    assert [c["document_id"] for c in tied.items] == ["d1", "d2"]

    plain = asyncio.run(
        search_in_steps(
            "orig", [], k=1, document_id=None, config=RetrievalConfig(), index=_EmptyIndex()
        )
    )
    assert plain.items == []


def test_retrieve_skips_planning_on_empty_index_and_when_disabled(monkeypatch) -> None:
    plan_calls = 0

    async def fail_plan(_q: str) -> list[str]:
        nonlocal plan_calls
        plan_calls += 1
        return ["q1"]

    async def fake_search(question, k, document_id, config, index, query_vector=None):
        del question, k, document_id, config, index, query_vector
        return SearchResult(items=[], reranked=None, timings_ms={"total": 1.0})

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: object())
    monkeypatch.setattr(retrieval, "ChromaBm25Index", lambda *_a, **_kw: _EmptyIndex())
    monkeypatch.setattr(retrieval, "plan_searches", fail_plan)
    monkeypatch.setattr(retrieval, "search", fake_search)

    # Disabled (default): no planning call
    asyncio.run(retrieval.retrieve("Question?"))
    assert plan_calls == 0

    # Enabled on empty index: still no planning call
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls(steps=True)),
    )
    res = asyncio.run(retrieval.retrieve("Question?"))
    assert plan_calls == 0
    assert res.timings_ms["planning"] == 0.0


def test_retrieve_populated_index_with_steps_disabled_never_calls_planner(monkeypatch) -> None:
    class _PopulatedIndex(_EmptyIndex):
        def count(self) -> int:
            return 3

    async def fail_plan(_q: str) -> list[str]:
        raise AssertionError("plan_searches must not be called when steps is False")

    async def fake_search(question, k, document_id, config, index, query_vector=None):
        del question, k, document_id, config, index, query_vector
        return SearchResult(items=[_cand("d1", 0, 0.9)], reranked=True, timings_ms={"total": 1.0})

    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: object())
    monkeypatch.setattr(retrieval, "ChromaBm25Index", lambda *_a, **_kw: _PopulatedIndex())
    monkeypatch.setattr(retrieval, "plan_searches", fail_plan)
    monkeypatch.setattr(retrieval, "search", fake_search)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls(steps=False)),
    )

    res = asyncio.run(retrieval.retrieve("Question?"))
    assert "planning" not in res.timings_ms
    assert len(res.items) == 1
