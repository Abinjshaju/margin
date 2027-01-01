"""Time limits, the circuit breaker, the fallback model and keyword-only search."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from margin.errors import ServiceUnavailable
from margin.services import generation, planning, providers, retrieval
from margin.services.providers import ModelEndpoint, ModelUnavailable, call_model
from margin.services.records import Candidate
from margin.services.resilience import CircuitBreaker
from margin.services.search import RetrievalConfig, SearchResult, pipeline, qdrant_errors

PRIMARY = ModelEndpoint("http://primary.test/v1", "key", "big")
FALLBACK = ModelEndpoint("http://fallback.test/v1", "key", "small")


def _candidate(text: str = "Evidence", score: float = 0.9) -> Candidate:
    return {
        "text": text,
        "document": "a.txt",
        "document_id": "d",
        "version_id": "v",
        "source_url": None,
        "page": 1,
        "chunk_id": 0,
        "score": score,
    }


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


def test_the_breaker_opens_after_repeated_failures_and_tries_once_per_cooldown() -> None:
    clock = Clock()
    breaker = CircuitBreaker(failures_to_open=2, cooldown_seconds=30, clock=clock)
    breaker.record_failure()
    assert breaker.allows_call()
    breaker.record_failure()
    assert breaker.is_open and not breaker.allows_call()

    clock.now += 31
    assert breaker.allows_call()
    assert not breaker.allows_call(), "only one trial per cooldown"

    clock.now += 31
    assert breaker.allows_call()
    breaker.record_success()
    assert breaker.allows_call() and breaker.allows_call()


def test_a_success_forgets_earlier_failures() -> None:
    breaker = CircuitBreaker(failures_to_open=2, clock=Clock())
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.allows_call()


def test_a_hung_model_is_given_up_within_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "model_timeout", lambda: 0.01)

    with pytest.raises(ModelUnavailable):
        asyncio.run(call_model("Model", PRIMARY, lambda: asyncio.sleep(60)))


def test_a_model_that_keeps_failing_is_not_called_again_right_away() -> None:
    calls = 0

    async def fail() -> None:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("down")

    async def scenario() -> None:
        for _ in range(5):
            with pytest.raises(ModelUnavailable):
                await call_model("Model", PRIMARY, fail)

    asyncio.run(scenario())
    assert calls == 3


def test_a_mistake_in_the_request_does_not_count_as_an_outage() -> None:
    async def fail() -> None:
        raise ValueError("bad request")

    async def scenario() -> None:
        for _ in range(5):
            with pytest.raises(ValueError):
                await call_model("Model", PRIMARY, fail)

    asyncio.run(scenario())
    assert not providers.get_breaker(PRIMARY).is_open


@pytest.mark.parametrize(
    "name, value", [("MARGIN_MODEL_TIMEOUT_SECONDS", "0"), ("MARGIN_MODEL_MAX_RETRIES", "many")]
)
def test_unusable_limits_are_named(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        providers.model_timeout()
        providers.model_max_retries()


def _answering(monkeypatch: pytest.MonkeyPatch, down: set[str]) -> list[str]:
    asked: list[str] = []

    async def create(*, model: str, **_: Any) -> Any:
        asked.append(model)
        if model in down:
            raise httpx.ConnectError("down")
        message = SimpleNamespace(content=f"{model} says May [1]")
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(generation, "get_client", lambda _endpoint: client)
    monkeypatch.setattr(generation, "chat_endpoints", lambda: [PRIMARY, FALLBACK])
    return asked


def test_the_fallback_answers_only_while_the_chat_model_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    down: set[str] = set()
    asked = _answering(monkeypatch, down)

    first = asyncio.run(generation.generate_answer_details("When?", [_candidate()]))
    down.add("big")
    second = asyncio.run(generation.generate_answer_details("When?", [_candidate()]))

    assert (first.text, first.used_fallback) == ("big says May [1]", False)
    assert (second.text, second.used_fallback) == ("small says May [1]", True)
    assert asked == ["big", "big", "small"]


def test_both_models_down_is_an_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(monkeypatch, {"big", "small"})
    with pytest.raises(ModelUnavailable):
        asyncio.run(generation.generate_answer_details("When?", [_candidate()]))


def test_a_default_key_never_reaches_another_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("MARGIN_FALLBACK_CHAT_MODEL", "small")
    monkeypatch.delenv("MARGIN_FALLBACK_CHAT_API_KEY", raising=False)
    monkeypatch.setenv("MARGIN_FALLBACK_CHAT_BASE_URL", "https://api.openai.com/v1")
    endpoint = providers.resolve_fallback_endpoint()
    assert endpoint is not None and endpoint.api_key == "openai-key"

    monkeypatch.setenv("MARGIN_FALLBACK_CHAT_BASE_URL", "https://other.test/v1")
    with pytest.raises(Exception, match="MARGIN_FALLBACK_CHAT_API_KEY is not set"):
        providers.resolve_fallback_endpoint()


def test_planning_is_skipped_while_the_chat_model_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(3):
        providers.get_breaker(PRIMARY).record_failure()
    monkeypatch.setattr(planning, "resolve_endpoint", lambda _job: PRIMARY)
    monkeypatch.setattr(planning, "get_client", lambda _endpoint: pytest.fail("called the model"))
    assert asyncio.run(planning.plan_searches("When?")) == []


class WordIndex:
    """Finds one passage by its words; searching it by meaning is not expected."""

    async def has_passages(self, scope: Any) -> bool:
        return True

    async def dense_search(self, *_: Any) -> list[Candidate]:
        pytest.fail("no vector to search with")

    async def keyword_search(self, *_: Any) -> list[Candidate]:
        return [_candidate()]

    async def document_chunks(self, *_: Any) -> list[Candidate]:
        return []


def _embedding_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    async def down(*_: Any, **__: Any) -> Any:
        raise ModelUnavailable("Embedding model is unavailable")

    monkeypatch.setattr(pipeline, "embed_texts", down)


def test_keyword_search_carries_on_without_the_embedding_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _embedding_is_down(monkeypatch)
    scope: Any = None
    result = asyncio.run(
        pipeline.search("launch", 5, scope, RetrievalConfig.baseline(), WordIndex())
    )
    assert [item["text"] for item in result.items] == ["Evidence"]
    assert result.keyword_only and result.degraded


def test_a_search_by_meaning_alone_still_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _embedding_is_down(monkeypatch)
    scope: Any = None
    with pytest.raises(ModelUnavailable):
        asyncio.run(
            pipeline.search("launch", 5, scope, RetrievalConfig(keyword=False), WordIndex())
        )


@pytest.mark.parametrize(
    "minimum, reranked, kept",
    [("", True, 1), ("0.5", True, 0), ("0.2", True, 1), ("0.5", False, 1), ("0.5", None, 1)],
)
def test_weak_evidence_is_dropped_only_by_reranker_score(
    monkeypatch: pytest.MonkeyPatch, minimum: str, reranked: bool | None, kept: int
) -> None:
    async def found(*_: Any, **__: Any) -> SearchResult:
        return SearchResult([_candidate(score=0.3)], reranked, {})

    async def unplanned(*_: Any) -> tuple[None, float]:
        return None, 0.0

    async def unchanged(items: list[Candidate], *_: Any, **__: Any) -> list[Candidate]:
        return items

    monkeypatch.setenv("MARGIN_MIN_EVIDENCE_SCORE", minimum)
    monkeypatch.setattr(retrieval, "search", found)
    monkeypatch.setattr(retrieval, "_plan_if_enabled", unplanned)
    monkeypatch.setattr(retrieval, "expand_matches", unchanged)
    scope: Any = None
    assert len(asyncio.run(retrieval.retrieve("When?", scope, WordIndex())).items) == kept


@pytest.mark.parametrize("failures, works", [(1, True), (2, False)])
def test_an_index_read_is_tried_twice(
    monkeypatch: pytest.MonkeyPatch, failures: int, works: bool
) -> None:
    monkeypatch.setattr(qdrant_errors, "READ_RETRY_SECONDS", 0)
    calls = 0

    async def read() -> str:
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise OSError("connection dropped")
        return "found"

    if works:
        assert asyncio.run(qdrant_errors.qdrant_read(read)) == "found"
    else:
        with pytest.raises(ServiceUnavailable):
            asyncio.run(qdrant_errors.qdrant_read(read))
    assert calls == 2
