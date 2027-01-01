"""The real app against the real test databases, with a fake model server on loopback."""

from __future__ import annotations

import asyncio
import json
import select
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from margin.engine import Engine
from margin.imports.delete import run_delete
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.main import create_app
from margin.services import providers, tokens
from margin.services.search import reranking
from margin.settings import Settings
from margin.storage import jobs, keys, libraries
from margin.storage.database import migrate, open_database

EMBEDDING_DIMENSIONS = 768
ANSWER_PARTS = ("The launch is ", "in May [1].")


@dataclass
class FakeModels:
    """What the fake server should do next, and what it has seen."""

    embedding_status: int = 200
    chat_status: int = 200
    planning_status: int = 200
    break_stream: bool = False
    # When set, a streamed answer pauses after its first part until the event is set.
    gate: threading.Event | None = None
    stream_abandoned: threading.Event = field(default_factory=threading.Event)
    chat_calls: int = 0
    planning_calls: int = 0
    url: str = ""


def _chat_body(content: str) -> dict[str, Any]:
    return {
        "id": "answer",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _delta_body(content: str) -> dict[str, Any]:
    return {
        "id": "answer",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake-chat",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }


class _Handler(BaseHTTPRequestHandler):
    models: FakeModels

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            self._embeddings(body)
        elif "search queries" in body["messages"][0]["content"]:
            self.models.planning_calls += 1
            plan = json.dumps({"queries": ["launch date"]})
            self._json(self.models.planning_status, _chat_body(plan))
        else:
            self.models.chat_calls += 1
            if body.get("stream") and self.models.chat_status == 200:
                self._stream()
            else:
                self._json(self.models.chat_status, _chat_body("".join(ANSWER_PARTS)))

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        if status != 200:
            payload = {"error": {"message": "private provider detail"}}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("x-should-retry", "false")
        self.end_headers()
        self.wfile.write(data)

    def _embeddings(self, body: dict[str, Any]) -> None:
        vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
        data = [
            {"object": "embedding", "index": index, "embedding": vector}
            for index in range(len(body["input"]))
        ]
        self._json(
            self.models.embedding_status,
            {"object": "list", "data": data, "model": "fake-embedding"},
        )

    def _event(self, payload: dict[str, Any] | str) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.wfile.write(f"data: {text}\n\n".encode())
        self.wfile.flush()

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self._event(_delta_body(ANSWER_PARTS[0]))
        if self.models.break_stream:
            self._event({"error": {"message": "private provider detail"}})
            return
        if self.models.gate is not None and not self._wait_at_gate(self.models.gate):
            self.models.stream_abandoned.set()
            return
        self._event(_delta_body(ANSWER_PARTS[1]))
        self._event("[DONE]")

    def _wait_at_gate(self, gate: threading.Event) -> bool:
        """False if the caller closed the connection while the answer was paused."""
        for _ in range(200):
            if gate.wait(0.05):
                return True
            readable, _, _ = select.select([self.connection], [], [], 0)
            if readable and self._closed():
                return False
        return True

    def _closed(self) -> bool:
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except ConnectionError:
            return True


def _serve(state: FakeModels) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"models": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    state.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _fake_ranker(tokenizer: Any) -> SimpleNamespace:
    """Keeps the order it is given, so no model is downloaded."""

    def rerank(request: Any) -> list[dict[str, Any]]:
        return [
            {**passage, "score": 1.0 - index / 100}
            for index, passage in enumerate(request.passages)
        ]

    return SimpleNamespace(tokenizer=tokenizer, rerank=rerank)


def _point_models_at(monkeypatch: pytest.MonkeyPatch, url: str, tokenizer: Any) -> None:
    for job, model in (("EMBEDDING", "nomic-embed-text:latest"), ("CHAT", "fake-chat")):
        monkeypatch.setenv(f"MARGIN_{job}_BASE_URL", url)
        monkeypatch.setenv(f"MARGIN_{job}_MODEL", model)
        monkeypatch.delenv(f"MARGIN_{job}_API_KEY", raising=False)
    monkeypatch.delenv("MARGIN_PROMPT_TOKENS", raising=False)
    ranker = _fake_ranker(tokenizer)
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: ranker)
    monkeypatch.setattr(tokens, "get_flashrank_ranker", lambda: ranker)
    providers.get_client.cache_clear()


async def _empty_database(url: str) -> None:
    pool = await open_database(url)
    try:
        await migrate(pool)
        rows = await pool.fetch(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name <> 'schema_migrations'"
        )
        names = ", ".join(f'"{row["table_name"]}"' for row in rows)
        await pool.execute(f"TRUNCATE TABLE {names} RESTART IDENTITY CASCADE")
    finally:
        await pool.close()


def _drop_collections(qdrant_url: str, prefix: str) -> None:
    client = QdrantClient(url=qdrant_url)
    try:
        aliases = [a.alias_name for a in client.get_aliases().aliases]
        client.update_collection_aliases(
            change_aliases_operations=[
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
                for alias in aliases
                if alias.startswith(prefix)
            ]
        )
        for collection in client.get_collections().collections:
            if collection.name.startswith(prefix):
                client.delete_collection(collection.name)
    finally:
        client.close()


@dataclass(frozen=True)
class Library:
    library_id: UUID
    writer: dict[str, str]
    reader: dict[str, str]
    write_key_id: UUID


async def _run_queued_jobs(engine: Engine) -> None:
    while (job := await jobs.claim(engine.pool, IMPORT_LEASE)) is not None:
        if job.kind == "delete":
            await run_delete(engine, job)
        else:
            await run_import(engine, job)


@dataclass
class Api:
    app: FastAPI
    client: TestClient
    models: FakeModels

    @property
    def engine(self) -> Engine:
        engine: Engine = self.app.state.engine
        return engine

    def call(self, function: Any, *args: Any) -> Any:
        """Run a coroutine on the app's own event loop, where its connections live."""
        assert self.client.portal is not None
        return self.client.portal.call(function, *args)

    def sql(self, query: str, *args: Any) -> list[asyncpg.Record]:
        return self.call(self.engine.pool.fetch, query, *args)

    def library(self) -> Library:
        pool = self.engine.pool
        library_id = self.call(libraries.create, pool, f"library-{uuid4().hex[:8]}")

        async def make_key(can_write: bool) -> keys.NewKey:
            return await keys.create(pool, library_id, can_write=can_write)

        write, read = self.call(make_key, True), self.call(make_key, False)
        return Library(
            library_id=library_id,
            writer={"Authorization": f"Bearer {write.secret}"},
            reader={"Authorization": f"Bearer {read.secret}"},
            write_key_id=write.key_id,
        )

    def key(self, library: Library, *groups: str, can_write: bool = False) -> dict[str, str]:
        """Headers of one more key for a library, holding exactly these access groups."""

        async def make() -> keys.NewKey:
            return await keys.create(
                self.engine.pool, library.library_id, can_write=can_write, access=groups
            )

        return {"Authorization": f"Bearer {self.call(make).secret}"}

    def upload(
        self,
        headers: dict[str, str],
        content: bytes = b"The launch is planned for May.",
        filename: str = "plan.txt",
        **fields: str,
    ) -> Any:
        return self.client.post(
            "/v1/documents",
            headers=headers,
            files={"file": (filename, content)},
            data=fields,
        )

    def drain(self) -> None:
        """Do the worker's part."""
        self.call(_run_queued_jobs, self.engine)

    def ready_document(self, library: Library, **upload: Any) -> str:
        response = self.upload(library.writer, **upload)
        assert response.status_code == 202, response.text
        self.drain()
        return str(response.json()["document"]["id"])


def run_api(
    test_database_url: str,
    test_qdrant_prefix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tokenizer: Any,
) -> Iterator[Api]:
    """Each test module turns this into its fixture: `api = pytest.fixture(run_api)`."""
    import os

    qdrant_url = os.environ["MARGIN_TEST_QDRANT_URL"]
    state = FakeModels()
    server = _serve(state)
    _point_models_at(monkeypatch, state.url, tokenizer)
    asyncio.run(_empty_database(test_database_url))
    settings = Settings(
        database_url=test_database_url,
        qdrant_url=qdrant_url,
        data_dir=tmp_path / "data",
        cors_origins=("http://localhost:3000",),
        host="127.0.0.1",
        port=8000,
        max_queued_imports=100,
        max_disk_gb=40,
        min_free_disk_gb=1,
    )
    app = create_app(settings, alias_name=f"{test_qdrant_prefix}passages")
    try:
        with TestClient(app) as client:
            yield Api(app, client, state)
    finally:
        if state.gate is not None:
            state.gate.set()
        server.shutdown()
        server.server_close()
        providers.get_client.cache_clear()
        _drop_collections(qdrant_url, test_qdrant_prefix)
