import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import openai
import pytest
from fastapi import HTTPException
from openai import AsyncOpenAI, omit

from margin.services import generation, providers


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_CHAT_MODEL",
        "GROQ_API_KEY",
        *(
            f"MARGIN_{job}_{field}"
            for job in ("EMBEDDING", "CHAT", "JUDGE")
            for field in ("BASE_URL", "API_KEY", "MODEL")
        ),
    ):
        monkeypatch.delenv(name, raising=False)
    cached_client = providers.get_client
    cached_client.cache_clear()
    yield
    cached_client.cache_clear()


def test_existing_defaults_and_legacy_model_overrides(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    assert providers.resolve_endpoint("embedding") == providers.ModelEndpoint(
        None, "openai-test", "text-embedding-3-small"
    )
    assert providers.resolve_endpoint("chat") == providers.ModelEndpoint(
        None, "openai-test", "gpt-6-luna"
    )
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "legacy-embedding")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "legacy-chat")
    assert providers.resolve_endpoint("embedding").model == "legacy-embedding"
    assert providers.resolve_endpoint("chat").model == "legacy-chat"


def test_chat_settings_match_what_each_model_accepts():
    assert providers.chat_settings("gpt-6-luna", 0.1, 400) == {
        "temperature": 0.1,
        "reasoning_effort": "none",
        "max_completion_tokens": 400,
    }
    assert providers.chat_settings("gpt-6-luna", 0.1, reasoning_effort="low") == {
        "reasoning_effort": "low"
    }
    assert providers.chat_settings("gpt-6-astra", 0.1) == {"reasoning_effort": "low"}
    assert providers.chat_settings("gemma4", 0.1, 400) == {"temperature": 0.1, "max_tokens": 400}


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_job_overrides_are_independent_and_read_at_call_time(monkeypatch, job):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    before = {name: providers.resolve_endpoint(name) for name in ("embedding", "chat", "judge")}
    for field, value in (
        ("BASE_URL", "https://provider.example/v1"),
        ("API_KEY", "job-key"),
        ("MODEL", "job-model"),
    ):
        monkeypatch.setenv(f"MARGIN_{job.upper()}_{field}", value)
    assert providers.resolve_endpoint(job) == providers.ModelEndpoint(
        "https://provider.example/v1", "job-key", "job-model"
    )
    for other in before.keys() - {job}:
        assert providers.resolve_endpoint(other) == before[other]


def test_judge_defaults_and_key_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-use")
    with pytest.raises(HTTPException) as error:
        providers.resolve_endpoint("judge")
    assert error.value.status_code == 500
    assert error.value.detail == "GROQ_API_KEY is not set"
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    assert providers.resolve_endpoint("judge") == providers.ModelEndpoint(
        "https://api.groq.com/openai/v1", "groq-test", "openai/gpt-oss-120b"
    )
    monkeypatch.setenv("MARGIN_JUDGE_API_KEY", "judge-test")
    assert providers.resolve_endpoint("judge").api_key == "judge-test"


def test_remote_judge_override_still_requires_its_own_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-use")
    monkeypatch.setenv("MARGIN_CHAT_API_KEY", "also-must-not-use")
    monkeypatch.setenv("MARGIN_JUDGE_BASE_URL", "https://judge.example/v1")
    with pytest.raises(HTTPException) as error:
        providers.resolve_endpoint("judge")
    assert error.value.detail == "MARGIN_JUDGE_API_KEY is not set"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_loopback_endpoints_need_no_key(monkeypatch, host, job):
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", f"http://{host}:11434/v1")
    assert providers.resolve_endpoint(job).api_key == "ollama"


@pytest.mark.parametrize(
    "url",
    [
        None,
        "https://remote.example/v1",
        "https://localhost.example/v1",
        "https://localhost@remote.example/v1",
    ],
)
@pytest.mark.parametrize("job", ["embedding", "chat"])
def test_remote_or_default_endpoint_requires_key(monkeypatch, url, job):
    if url:
        monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", url)
    with pytest.raises(HTTPException) as error:
        providers.resolve_endpoint(job)
    assert error.value.status_code == 500
    expected_key = f"MARGIN_{job.upper()}_API_KEY" if url else "OPENAI_API_KEY"
    assert error.value.detail == f"{expected_key} is not set"


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
@pytest.mark.parametrize(
    "url",
    [
        "https://other.example/v1",
        "https://api.openai.com.attacker.example/v1",
        "https://api.groq.com.attacker.example/v1",
        "https://api.openai.com@other.example/v1",
        "http://api.openai.com/v1",
        "http://api.groq.com/openai/v1",
    ],
)
def test_custom_remote_url_never_uses_default_credentials(monkeypatch, job, url):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-must-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "groq-must-not-leak")
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", url)
    with pytest.raises(HTTPException) as error:
        providers.resolve_endpoint(job)
    assert error.value.status_code == 500
    assert error.value.detail == f"MARGIN_{job.upper()}_API_KEY is not set"
    monkeypatch.setenv(f"MARGIN_{job.upper()}_API_KEY", "explicit-job-key")
    assert providers.resolve_endpoint(job).api_key == "explicit-job-key"


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_custom_url_never_receives_default_credentials(monkeypatch, job, host):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-must-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "groq-must-not-leak")
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", f"http://{host}:11434/v1")
    assert providers.resolve_endpoint(job).api_key == "ollama"


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_https_matching_provider_url_can_use_default_key(monkeypatch, job):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    host = "api.groq.com" if job == "judge" else "api.openai.com"
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", f"https://{host}/v1")
    assert providers.resolve_endpoint(job).api_key == (
        "groq-test" if job == "judge" else "openai-test"
    )


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_custom_url_cannot_use_other_provider_default_key(monkeypatch, job):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-must-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "groq-must-not-leak")
    host = "api.openai.com" if job == "judge" else "api.groq.com"
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", f"https://{host}/v1")
    with pytest.raises(HTTPException) as error:
        providers.resolve_endpoint(job)
    assert error.value.detail == f"MARGIN_{job.upper()}_API_KEY is not set"


def test_endpoint_is_frozen_and_clients_are_cached_per_endpoint(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(providers, "AsyncOpenAI", factory)
    endpoint = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    with pytest.raises(FrozenInstanceError):
        endpoint.model = "other"
    first = providers.get_client(endpoint)
    assert (
        providers.get_client(
            providers.ModelEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model)
        )
        is first
    )
    factory.assert_called_once_with(
        base_url=endpoint.base_url,
        api_key="ollama",
        timeout=openai.Timeout(180, connect=5),
        max_retries=2,
    )
    providers.get_client(providers.ModelEndpoint(endpoint.base_url, "new-key", endpoint.model))
    providers.get_client(
        providers.ModelEndpoint("http://localhost:1234/v1", "ollama", endpoint.model)
    )
    providers.get_client(providers.ModelEndpoint(endpoint.base_url, "ollama", "other-model"))
    assert factory.call_count == 4


@pytest.mark.parametrize(
    "model",
    [
        "nomic-embed-text",
        "nomic-embed-text:latest",
        "nomic-embed-text:v1.5",
        "text-embedding-3-small",
        "other-nomic-embed-text:latest",
    ],
)
@pytest.mark.parametrize("kind", ["document", "query"])
def test_embedding_prefixes_batching_and_order(monkeypatch, model, kind):
    monkeypatch.setenv("MARGIN_EMBEDDING_MODEL", model)
    monkeypatch.setenv("MARGIN_EMBEDDING_BASE_URL", "http://localhost:11434/v1")
    create = AsyncMock(
        side_effect=lambda **kwargs: SimpleNamespace(
            data=[SimpleNamespace(embedding=[float(i)]) for i in range(len(kwargs["input"]))]
        )
    )
    monkeypatch.setattr(
        providers,
        "get_client",
        lambda endpoint: SimpleNamespace(embeddings=SimpleNamespace(create=create)),
    )
    texts = [f"text {i}" for i in range(101)]
    result = asyncio.run(providers.embed_texts(texts, kind))
    prefix = f"search_{kind}: " if model.split(":", 1)[0] == "nomic-embed-text" else ""
    assert create.call_count == 2
    assert create.call_args_list[0].kwargs == {
        "model": model,
        "input": [prefix + text for text in texts[:100]],
        "dimensions": 768 if model == "text-embedding-3-small" else omit,
    }
    assert create.call_args_list[1].kwargs["input"] == [prefix + texts[100]]
    assert result == [[float(i)] for i in range(100)] + [[0.0]]
    assert texts[0] == "text 0"


@pytest.mark.parametrize(
    "model, size", [("text-embedding-3-small", 768), ("nomic-embed-text:latest", None)]
)
def test_only_models_that_can_shorten_are_asked_for_a_size(monkeypatch, model, size):
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        data = [{"object": "embedding", "index": 0, "embedding": [0.5]}]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": model, "usage": usage}
        )

    client = AsyncOpenAI(
        api_key="test",
        base_url="http://model.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    monkeypatch.setattr(providers, "get_client", lambda endpoint: client)
    endpoint = providers.ModelEndpoint("http://model.test/v1", "test", model)
    asyncio.run(providers.embed_texts(["text"], "query", endpoint))
    assert sent[0].get("dimensions") == size


@pytest.mark.parametrize("streaming", [False, True])
def test_generation_uses_chat_endpoint_for_both_modes(monkeypatch, streaming):
    monkeypatch.setenv("MARGIN_CHAT_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MARGIN_CHAT_MODEL", "local-chat")
    endpoints = []

    @asynccontextmanager
    async def stream():
        async def chunks():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer [1]"))]
            )

        yield chunks()

    response = (
        stream()
        if streaming
        else SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer [1]"))]
        )
    )
    create = AsyncMock(return_value=response)

    def client(endpoint):
        endpoints.append(endpoint)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(generation, "get_client", client)
    context = [{"text": "Evidence", "document": "test.pdf", "page": 1, "chunk_id": 0}]

    async def run_stream():
        return [
            event async for event in generation.generate_grounded_stream("question", context, None)
        ]

    output = asyncio.run(
        run_stream() if streaming else generation.generate_grounded_answer("question", context)
    )
    assert output
    assert endpoints == [
        providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "local-chat")
    ]
    assert create.call_args.kwargs["model"] == "local-chat"
