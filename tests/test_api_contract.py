"""API rules that need no database: errors, request IDs, CORS, limits and startup."""

from __future__ import annotations

import ast
import asyncio
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from margin.api import limits, upload
from margin.errors import InvalidRequest, MarginError, Overloaded, TooLarge
from margin.main import create_app
from margin.services import providers
from margin.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": "",
        "qdrant_url": "http://127.0.0.1:1",
        "data_dir": Path("unused"),
        "cors_origins": ("http://localhost:3000",),
        "host": "127.0.0.1",
        "port": 8000,
        "max_queued_imports": 10,
        "max_disk_gb": 1,
        "min_free_disk_gb": 1,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def app() -> FastAPI:
    return create_app(_settings())


def _assert_error(response: Any, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"code", "message", "request_id"}
    assert body["code"] == code
    assert body["request_id"] == response.headers["x-request-id"]


def test_unknown_route_uses_the_shared_error_shape(app: FastAPI) -> None:
    _assert_error(TestClient(app).get("/v1/nothing"), 404, "not_found")


def test_wrong_method_uses_the_shared_error_shape(app: FastAPI) -> None:
    _assert_error(TestClient(app).put("/health"), 405, "method_not_allowed")


@pytest.mark.parametrize("header", [None, "Basic abc", "Bearer", "margin_abc"])
def test_missing_or_malformed_key_is_401_with_a_challenge(app: FastAPI, header: str | None) -> None:
    headers = {"Authorization": header} if header else {}
    response = TestClient(app).get("/v1/documents", headers=headers)
    _assert_error(response, 401, "unauthorized")
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_well_formed_client_request_id_is_kept(app: FastAPI) -> None:
    response = TestClient(app).get("/health", headers={"X-Request-ID": "abc.DEF_1-2"})
    assert response.headers["x-request-id"] == "abc.DEF_1-2"


@pytest.mark.parametrize("sent", ["x" * 65, "has space", "semi;colon"])
def test_a_malformed_client_request_id_is_replaced(app: FastAPI, sent: str) -> None:
    response = TestClient(app).get("/health", headers={"X-Request-ID": sent})
    assert response.headers["x-request-id"] not in {"", sent}


def test_unexpected_errors_hide_their_text_and_are_logged(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    @app.get("/boom")
    async def boom() -> None:
        # Joined at run time: the logged traceback quotes source lines.
        raise RuntimeError("-".join(["secret", "dsn", "and", "question"]))

    with caplog.at_level(logging.ERROR):
        response = TestClient(app).get("/boom", headers={"Origin": "http://localhost:3000"})
    _assert_error(response, 500, "internal_error")
    assert response.json()["message"] == "Something went wrong."
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert response.json()["request_id"] in caplog.text
    assert "RuntimeError" in caplog.text
    assert "secret-dsn-and-question" not in caplog.text


def test_cors_allows_the_headers_and_methods_the_web_app_sends(app: FastAPI) -> None:
    response = TestClient(app).options(
        "/v1/documents",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "authorization,idempotency-key,x-request-id",
        },
    )
    assert response.status_code == 200, response.text
    assert "DELETE" in response.headers["access-control-allow-methods"]
    assert "x-request-id" in response.headers
    exposed = TestClient(app).get("/health", headers={"Origin": "http://localhost:3000"})
    assert "Retry-After" in exposed.headers["access-control-expose-headers"]
    assert "X-Request-ID" in exposed.headers["access-control-expose-headers"]


def test_openapi_documents_the_error_shape(app: FastAPI) -> None:
    schema = app.openapi()
    responses = schema["paths"]["/v1/search"]["post"]["responses"]
    for status in ("401", "422", "429", "503"):
        reference = responses[status]["content"]["application/json"]["schema"]["$ref"]
        assert reference.endswith("/ErrorBody")


def _lifespan_messages(app: FastAPI) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "lifespan.startup"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def run() -> None:
        with pytest.raises(MarginError):
            await app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)

    asyncio.run(run())
    return sent


def test_startup_failure_is_reported_as_one_line(app: FastAPI) -> None:
    (message,) = _lifespan_messages(app)
    assert message["type"] == "lifespan.startup.failed"
    assert "MARGIN_DATABASE_URL is required" in message["message"]
    assert "\n" not in message["message"].strip()


def test_unreachable_postgres_is_reported_without_its_address() -> None:
    settings = _settings(database_url="postgresql://user:hunter2@127.0.0.1:1/margin")
    (message,) = _lifespan_messages(create_app(settings))
    assert "Postgres" in message["message"]
    assert "hunter2" not in message["message"]
    assert "127.0.0.1" not in message["message"]
    assert "\n" not in message["message"].strip()


def _multipart_request(body: bytes, headers: dict[str, str]) -> tuple[Request, list[int]]:
    reads: list[int] = []

    async def receive() -> dict[str, Any]:
        reads.append(1)
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/documents",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "app": object(),
    }
    return Request(scope, receive), reads


BOUNDARY = "margin-test"
FORM_TYPE = {"content-type": f"multipart/form-data; boundary={BOUNDARY}"}


def _form(*parts: tuple[str, str | None, bytes]) -> bytes:
    body = b""
    for name, filename, data in parts:
        disposition = f'form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        body += f"--{BOUNDARY}\r\nContent-Disposition: {disposition}\r\n\r\n".encode()
        body += data + b"\r\n"
    return body + f"--{BOUNDARY}--\r\n".encode()


async def _read(request: Request) -> tuple[Any, bytes]:
    async with upload.read_upload(request) as parsed:
        return parsed, b"".join([chunk async for chunk in parsed.chunks])


def test_upload_form_becomes_an_upload_in_chunks() -> None:
    body = _form(
        ("file", "a.txt", b"x" * 200_000),
        ("source_id", None, b"doc-1"),
        ("metadata", None, b'{"team": "blue"}'),
    )
    request, _ = _multipart_request(body, {**FORM_TYPE, "idempotency-key": "k-1"})
    parsed, data = asyncio.run(_read(request))
    assert (parsed.filename, parsed.source_id, parsed.idempotency_key) == ("a.txt", "doc-1", "k-1")
    assert parsed.metadata == {"team": "blue"}
    assert data == b"x" * 200_000


def test_a_declared_oversized_body_is_refused_before_it_is_read() -> None:
    headers = {**FORM_TYPE, "content-length": str(upload.MAX_BODY_BYTES + 1)}
    request, reads = _multipart_request(b"", headers)
    with pytest.raises(TooLarge):
        asyncio.run(_read(request))
    assert reads == []


def test_an_undeclared_oversized_body_is_refused_while_reading() -> None:
    body = _form(("file", "a.txt", b"x" * upload.MAX_BODY_BYTES))
    request, _ = _multipart_request(body, FORM_TYPE)
    with pytest.raises(TooLarge):
        asyncio.run(_read(request))


@pytest.mark.parametrize(
    "parts",
    [
        [("file", "a.txt", b"x"), ("surprise", None, b"1")],
        [("file", "a.txt", b"x"), ("source_id", None, b"a"), ("source_id", None, b"b")],
        [("source_id", None, b"a")],
        [("file", None, b"not a file")],
        [("file", "a.txt", b"x"), ("metadata", None, b"[1]")],
        [("file", "a.txt", b"x"), ("metadata", None, b'{"a": 1}')],
        [("file", "a.txt", b"x"), ("metadata", None, b"{")],
    ],
)
def test_an_unexpected_form_is_422(parts: list[tuple[str, str | None, bytes]]) -> None:
    request, _ = _multipart_request(_form(*parts), FORM_TYPE)
    with pytest.raises(MarginError) as error:
        asyncio.run(_read(request))
    assert error.value.status == 422
    assert not isinstance(error.value, InvalidRequest)


def test_a_full_slot_pool_refuses_after_waiting_and_recovers() -> None:
    async def scenario() -> None:
        slots = limits.Slots(1, wait_seconds=0.05)
        async with slots.hold():
            with pytest.raises(Overloaded):
                await slots.acquire()
        async with slots.hold():
            pass

    asyncio.run(scenario())


def _status_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://model.invalid/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError("secret", response=response, body=None)


@pytest.mark.parametrize(
    "failure",
    [
        openai.APIConnectionError(request=httpx.Request("POST", "http://model.invalid")),
        openai.APITimeoutError(request=httpx.Request("POST", "http://model.invalid")),
        httpx.ReadError("secret"),
        *[_status_error(status) for status in (401, 403, 404, 429, 500, 503)],
    ],
)
def test_model_outages_become_model_unavailable(failure: Exception) -> None:
    with (
        pytest.raises(providers.ModelUnavailable) as error,
        providers.model_errors("Answering model"),
    ):
        raise failure
    assert "secret" not in error.value.message


def test_a_bad_model_request_is_not_called_an_outage() -> None:
    with pytest.raises(openai.APIStatusError), providers.model_errors("Answering model"):
        raise _status_error(400)


def test_the_chat_stream_is_closed_when_the_reader_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from margin.services import generation

    class Stream:
        closed = False

        async def __aenter__(self) -> AsyncIterator[Any]:
            async def chunks() -> AsyncIterator[Any]:
                while True:
                    delta = SimpleNamespace(content="word")
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

            return chunks()

        async def __aexit__(self, *_exc: object) -> None:
            Stream.closed = True

    async def create(**_kwargs: Any) -> Stream:
        return Stream()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(generation, "resolve_endpoint", lambda _job: SimpleNamespace(model="m"))
    monkeypatch.setattr(generation, "get_client", lambda _endpoint: client)
    context: Any = [
        {
            "text": "Evidence",
            "document": "a.txt",
            "document_id": "d",
            "version_id": "v",
            "source_url": None,
            "page": 1,
            "chunk_id": 0,
            "score": 1.0,
        }
    ]

    async def read_until_first_delta() -> None:
        events = generation.generate_grounded_stream("question", context, None)
        async for event in events:
            if event.startswith("event: delta"):
                break
        await events.aclose()

    asyncio.run(read_until_first_delta())
    assert Stream.closed


def test_only_the_old_keyword_index_imports_chromadb() -> None:
    allowed = {"margin/services/search/index.py", "margin/services/search/bm25_cache.py"}
    found = set()
    for path in (ROOT / "margin").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name.split(".")[0] == "chromadb" for name in names):
                found.add(path.relative_to(ROOT).as_posix())
    assert found <= allowed
