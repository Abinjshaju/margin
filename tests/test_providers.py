import asyncio
from dataclasses import FrozenInstanceError
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from margin.services import generation, ingestion, providers, retrieval, vector_store
from margin.services.search import RetrievalConfig, pipeline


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
        None, "openai-test", "gpt-4o-mini"
    )
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "legacy-embedding")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "legacy-chat")
    assert providers.resolve_endpoint("embedding").model == "legacy-embedding"
    assert providers.resolve_endpoint("chat").model == "legacy-chat"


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
    factory.assert_called_once_with(base_url=endpoint.base_url, api_key="ollama")
    providers.get_client(providers.ModelEndpoint(endpoint.base_url, "new-key", endpoint.model))
    providers.get_client(
        providers.ModelEndpoint("http://localhost:1234/v1", "ollama", endpoint.model)
    )
    providers.get_client(providers.ModelEndpoint(endpoint.base_url, "ollama", "other-model"))
    assert factory.call_count == 4


def test_collection_names_preserve_default_and_slug_other_models():
    assert providers.collection_name("text-embedding-3-small") == "margin_documents"
    assert providers.collection_name("nomic-embed-text") == "margin_documents_nomic-embed-text"
    name = providers.collection_name("org/model:latest")
    assert name.startswith("margin_documents_")
    assert "/" not in name and ":" not in name


def test_nomic_latest_alias_shares_collection_but_version_tags_do_not():
    base = providers.collection_name("nomic-embed-text")
    assert providers.collection_name("nomic-embed-text:latest") == base
    assert providers.collection_name("nomic-embed-text:v1.5") != base
    assert providers.collection_name("nomic-embed-text:v1.5") != providers.collection_name(
        "nomic-embed-text:v1.0"
    )
    empty_a = providers.collection_name("---")
    empty_b = providers.collection_name("???")
    empty_c = providers.collection_name("中文")
    assert len({empty_a, empty_b, empty_c}) == 3
    for generated in (empty_a, empty_b, empty_c):
        assert 3 <= len(generated) <= 63
        assert generated[0].isalnum() and generated[-1].isalnum()


def test_collection_names_separate_colliding_and_case_distinct_models(tmp_path, monkeypatch):
    import chromadb

    from margin.services import vector_store

    assert providers.collection_name("org-model") == "margin_documents_org-model"
    assert providers.collection_name("org/model") != providers.collection_name("org-model")
    assert providers.collection_name("embed:v1.5") != providers.collection_name("embed-v1-5")
    assert providers.collection_name("Model") != providers.collection_name("model")

    for model_id in ("org/model", "org-model", "embed:v1.5", "embed-v1-5", "Model", "model"):
        name = providers.collection_name(model_id)
        assert 3 <= len(name) <= 63
        assert name[0].isalnum() and name[-1].isalnum()

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    monkeypatch.setattr(vector_store, "_chroma_client", client)

    monkeypatch.setattr(vector_store, "get_model_name", lambda _role: "org/model")
    col_slash = vector_store.get_chroma_collection()
    col_slash.add(ids=["c1"], documents=["from slash model"], embeddings=[[1.0, 0.0]])

    monkeypatch.setattr(vector_store, "get_model_name", lambda _role: "org-model")
    col_dash = vector_store.get_chroma_collection()
    assert col_dash.count() == 0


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
    }
    assert create.call_args_list[1].kwargs["input"] == [prefix + texts[100]]
    assert result == [[float(i)] for i in range(100)] + [[0.0]]
    assert texts[0] == "text 0"


def test_ingestion_and_search_use_correct_embedding_kind(monkeypatch):
    embed = AsyncMock(return_value=[[0.5]])
    monkeypatch.setattr(ingestion, "embed_texts", embed)
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    from uuid import UUID

    from margin.scope import LibraryScope, SearchScope

    index = Mock()
    index.has_passages = AsyncMock(return_value=True)
    index.dense_search = AsyncMock(
        return_value=[
            {
                "text": "document",
                "document": "test.pdf",
                "document_id": "doc-1",
                "version_id": "doc-1",
                "source_url": None,
                "chunk_id": 0,
                "page": 1,
                "score": 0.5,
            }
        ]
    )
    index.keyword_search = AsyncMock(return_value=[])
    monkeypatch.setattr(
        ingestion, "read_pdf", lambda contents, limits: [{"text": "document", "page": 1}]
    )
    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: None)
    monkeypatch.setattr(ingestion, "ChromaBm25Index", lambda collection, tokenizer: index)
    upload = UploadFile(filename="test.pdf", file=BytesIO(b"%PDF-test"))
    asyncio.run(ingestion.process_document(upload))
    assert index.add.call_args.args[1] == [[0.5]]
    embed.assert_awaited_with(["document"], kind="document")
    scope = SearchScope(
        library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000"))
    )
    asyncio.run(pipeline.search("question", 1, scope, RetrievalConfig.baseline(), index))
    assert index.dense_search.call_args.args[1] == [0.5]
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

    monkeypatch.setattr(
        vector_store, "_chroma_client", SimpleNamespace(get_or_create_collection=get_collection)
    )
    monkeypatch.setattr(
        ingestion, "read_pdf", lambda contents, limits: [{"page": 1, "text": "old evidence"}]
    )
    monkeypatch.setattr(ingestion, "embed_texts", AsyncMock(return_value=[[0.1, 0.2]]))
    upload = UploadFile(filename="test.pdf", file=BytesIO(b"%PDF-test"))
    result = asyncio.run(ingestion.process_document(upload))
    assert result.chunks == 1
    assert vector_store.get_chroma_collection().count() == 1
    monkeypatch.setenv("MARGIN_EMBEDDING_MODEL", "nomic-embed-text")
    query = AsyncMock(side_effect=AssertionError("empty collection must not embed"))
    monkeypatch.setattr(pipeline, "embed_texts", query)
    assert asyncio.run(retrieval.retrieve_context("question", document_id=result.document_id)) == []
    query.assert_not_awaited()
    assert vector_store.get_chroma_collection().count() == 0
    monkeypatch.delenv("MARGIN_EMBEDDING_MODEL")
    assert vector_store.get_chroma_collection().count() == 1


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_empty_library_chat_needs_no_model_credentials(monkeypatch, tmp_path, route):
    from margin.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MARGIN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setattr(vector_store, "_chroma_client", None)
    factory = Mock(side_effect=AssertionError("Empty library must not create a model client"))
    monkeypatch.setattr(providers, "AsyncOpenAI", factory)
    with TestClient(app) as client:
        response = client.post(route, json={"question": "What is in this document?"})
    assert response.status_code == 200, response.text
    if route == "/chat":
        assert response.json() == {
            "answer": "I couldn't find any relevant context in the uploaded documents.",
            "citations": [],
            "sources": [],
            "reranked": None,
        }
    else:
        assert "couldn't find any relevant context" in response.text
        assert "event: done" in response.text
    assert (tmp_path / "chroma").is_dir()
    assert vector_store.get_chroma_collection().count() == 0
    factory.assert_not_called()


@pytest.mark.parametrize("streaming", [False, True])
def test_generation_uses_chat_endpoint_for_both_modes(monkeypatch, streaming):
    monkeypatch.setenv("MARGIN_CHAT_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MARGIN_CHAT_MODEL", "local-chat")
    endpoints = []

    async def chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer [1]"))]
        )

    response = (
        chunks()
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


def test_collection_name_for_symbol_only_model_cannot_match_a_plain_name():
    symbols = providers.collection_name("___")
    digest = symbols.rsplit("_", 1)[-1]

    assert providers.collection_name(digest) == f"margin_documents_{digest}"
    assert symbols != providers.collection_name(digest)
