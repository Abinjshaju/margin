import asyncio
from dataclasses import FrozenInstanceError
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, UploadFile

from margin.services import generation, ingestion, models, retrieval


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for name in (
        "OPENAI_API_KEY", "OPENAI_EMBEDDING_MODEL", "OPENAI_CHAT_MODEL", "GROQ_API_KEY",
        *(f"MARGIN_{job}_{field}" for job in ("EMBEDDING", "CHAT", "JUDGE")
          for field in ("BASE_URL", "API_KEY", "MODEL")),
    ):
        monkeypatch.delenv(name, raising=False)
    cached_client = models.get_client
    cached_client.cache_clear()
    yield
    cached_client.cache_clear()


def test_existing_defaults_and_legacy_model_overrides(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    assert models.resolve_endpoint("embedding") == models.ModelEndpoint(None, "openai-test", "text-embedding-3-small")
    assert models.resolve_endpoint("chat") == models.ModelEndpoint(None, "openai-test", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "legacy-embedding")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "legacy-chat")
    assert models.resolve_endpoint("embedding").model == "legacy-embedding"
    assert models.resolve_endpoint("chat").model == "legacy-chat"


@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_job_overrides_are_independent_and_read_at_call_time(monkeypatch, job):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    before = {name: models.resolve_endpoint(name) for name in ("embedding", "chat", "judge")}
    for field, value in (("BASE_URL", "https://provider.example/v1"), ("API_KEY", "job-key"), ("MODEL", "job-model")):
        monkeypatch.setenv(f"MARGIN_{job.upper()}_{field}", value)
    assert models.resolve_endpoint(job) == models.ModelEndpoint("https://provider.example/v1", "job-key", "job-model")
    for other in before.keys() - {job}:
        assert models.resolve_endpoint(other) == before[other]


def test_judge_defaults_and_key_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-use")
    with pytest.raises(HTTPException) as error:
        models.resolve_endpoint("judge")
    assert error.value.status_code == 500
    assert error.value.detail == "GROQ_API_KEY is not set"
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    assert models.resolve_endpoint("judge") == models.ModelEndpoint(
        "https://api.groq.com/openai/v1", "groq-test", "openai/gpt-oss-120b"
    )
    monkeypatch.setenv("MARGIN_JUDGE_API_KEY", "judge-test")
    assert models.resolve_endpoint("judge").api_key == "judge-test"


def test_remote_judge_override_still_requires_its_own_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-use")
    monkeypatch.setenv("MARGIN_CHAT_API_KEY", "also-must-not-use")
    monkeypatch.setenv("MARGIN_JUDGE_BASE_URL", "https://judge.example/v1")
    with pytest.raises(HTTPException) as error:
        models.resolve_endpoint("judge")
    assert error.value.detail == "GROQ_API_KEY is not set"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
@pytest.mark.parametrize("job", ["embedding", "chat", "judge"])
def test_loopback_endpoints_need_no_key(monkeypatch, host, job):
    monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", f"http://{host}:11434/v1")
    assert models.resolve_endpoint(job).api_key == "ollama"


@pytest.mark.parametrize("url", [None, "https://remote.example/v1", "https://localhost.example/v1", "https://localhost@remote.example/v1"])
@pytest.mark.parametrize("job", ["embedding", "chat"])
def test_remote_or_default_endpoint_requires_key(monkeypatch, url, job):
    if url:
        monkeypatch.setenv(f"MARGIN_{job.upper()}_BASE_URL", url)
    with pytest.raises(HTTPException) as error:
        models.resolve_endpoint(job)
    assert error.value.status_code == 500
    assert error.value.detail == "OPENAI_API_KEY is not set"


def test_endpoint_is_frozen_and_clients_are_cached_per_endpoint(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(models, "AsyncOpenAI", factory)
    endpoint = models.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    with pytest.raises(FrozenInstanceError):
        endpoint.model = "other"
    first = models.get_client(endpoint)
    assert models.get_client(models.ModelEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model)) is first
    factory.assert_called_once_with(base_url=endpoint.base_url, api_key="ollama")
    models.get_client(models.ModelEndpoint(endpoint.base_url, "new-key", endpoint.model))
    models.get_client(models.ModelEndpoint("http://localhost:1234/v1", "ollama", endpoint.model))
    models.get_client(models.ModelEndpoint(endpoint.base_url, "ollama", "other-model"))
    assert factory.call_count == 4


def test_collection_names_preserve_default_and_slug_other_models():
    assert models.collection_name("text-embedding-3-small") == "margin_documents"
    assert models.collection_name("nomic-embed-text") == "margin_documents_nomic-embed-text"
    name = models.collection_name("org/model:latest")
    assert name.startswith("margin_documents_")
    assert "/" not in name and ":" not in name


@pytest.mark.parametrize("model", ["nomic-embed-text", "text-embedding-3-small"])
@pytest.mark.parametrize("kind", ["document", "query"])
def test_embedding_prefixes_batching_and_order(monkeypatch, model, kind):
    monkeypatch.setenv("MARGIN_EMBEDDING_MODEL", model)
    monkeypatch.setenv("MARGIN_EMBEDDING_BASE_URL", "http://localhost:11434/v1")
    create = AsyncMock(side_effect=lambda **kwargs: SimpleNamespace(
        data=[SimpleNamespace(embedding=[float(i)]) for i in range(len(kwargs["input"]))]
    ))
    monkeypatch.setattr(models, "get_client", lambda endpoint: SimpleNamespace(embeddings=SimpleNamespace(create=create)))
    texts = [f"text {i}" for i in range(101)]
    result = asyncio.run(models.embed_texts(texts, kind))
    prefix = f"search_{kind}: " if model == "nomic-embed-text" else ""
    assert create.call_count == 2
    assert create.call_args_list[0].kwargs == {"model": model, "input": [prefix + text for text in texts[:100]]}
    assert create.call_args_list[1].kwargs["input"] == [prefix + texts[100]]
    assert result == [[float(i)] for i in range(100)] + [[0.0]]
    assert texts[0] == "text 0"


def test_existing_embedding_helpers_use_correct_kind(monkeypatch):
    embed = AsyncMock(return_value=[[0.5]])
    monkeypatch.setattr(ingestion, "embed_texts", embed)
    monkeypatch.setattr(retrieval, "embed_texts", embed)
    assert asyncio.run(ingestion._embed_texts(["document"])) == [[0.5]]
    embed.assert_awaited_with(["document"], kind="document")
    assert asyncio.run(retrieval._embed_query("question")) == [0.5]
    embed.assert_awaited_with(["question"], kind="query")


def test_switching_embedding_model_isolates_indexed_chunks(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    collections = {}

    def get_collection(name, metadata):
        if name not in collections:
            rows = []
            collections[name] = SimpleNamespace(
                add=lambda **kwargs: rows.extend(kwargs["documents"]), count=lambda: len(rows)
            )
        return collections[name]

    monkeypatch.setattr(ingestion, "_chroma_client", SimpleNamespace(get_or_create_collection=get_collection))
    monkeypatch.setattr(ingestion, "_extract_pages_from_pdf", lambda contents: [{"page": 1, "text": "old evidence"}])
    monkeypatch.setattr(ingestion, "_embed_texts", AsyncMock(return_value=[[0.1, 0.2]]))
    upload = UploadFile(filename="test.pdf", file=BytesIO(b"%PDF-test"))
    result = asyncio.run(ingestion.process_document(upload))
    assert result.chunks == 1
    assert ingestion.get_chroma_collection().count() == 1
    monkeypatch.setenv("MARGIN_EMBEDDING_MODEL", "nomic-embed-text")
    query = AsyncMock(side_effect=AssertionError("empty collection must not embed"))
    monkeypatch.setattr(retrieval, "_embed_query", query)
    assert asyncio.run(retrieval.retrieve_context("question", document_id=result.document_id)) == []
    query.assert_not_awaited()
    assert ingestion.get_chroma_collection().count() == 0
    monkeypatch.delenv("MARGIN_EMBEDDING_MODEL")
    assert ingestion.get_chroma_collection().count() == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_generation_uses_chat_endpoint_for_both_modes(monkeypatch, streaming):
    monkeypatch.setenv("MARGIN_CHAT_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MARGIN_CHAT_MODEL", "local-chat")
    endpoints = []

    async def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer [1]"))])

    response = chunks() if streaming else SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer [1]"))])
    create = AsyncMock(return_value=response)

    def client(endpoint):
        endpoints.append(endpoint)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(generation, "get_client", client)
    context = [{"text": "Evidence", "document": "test.pdf", "page": 1, "chunk_id": 0}]

    async def run_stream():
        return [event async for event in generation.generate_grounded_stream("question", context)]

    output = asyncio.run(run_stream() if streaming else generation.generate_grounded_answer("question", context))
    assert output
    assert endpoints == [models.ModelEndpoint("http://localhost:11434/v1", "ollama", "local-chat")]
    assert create.call_args.kwargs["model"] == "local-chat"
