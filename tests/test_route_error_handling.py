from __future__ import annotations

import asyncio
import logging
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

from margin.models.schemas import ChatRequest
from margin.routes import chat as chat_routes
from margin.routes import documents as document_routes
from margin.services import generation
from margin.services.search import SearchResult


def test_upload_logs_unexpected_error_and_returns_generic_detail(monkeypatch, caplog) -> None:
    async def boom(_file: UploadFile):
        raise RuntimeError("secret-storage-dsn-or-path")

    monkeypatch.setattr(document_routes, "process_document", boom)
    upload = UploadFile(filename="doc.pdf", file=BytesIO(b"%PDF-1.4\n"))

    with caplog.at_level(logging.ERROR), pytest.raises(HTTPException) as exc_info:
        asyncio.run(document_routes.upload_document(upload))

    assert exc_info.value.status_code == 500
    assert "secret-storage-dsn-or-path" not in str(exc_info.value.detail)
    assert any(
        "document_upload" in rec.message and rec.exc_info is not None for rec in caplog.records
    )


def test_upload_preserves_intentional_http_exception(monkeypatch) -> None:
    async def bad_pdf(_file: UploadFile):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    monkeypatch.setattr(document_routes, "process_document", bad_pdf)
    upload = UploadFile(filename="doc.txt", file=BytesIO(b"hello"))

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(document_routes.upload_document(upload))

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Only PDF files are supported"


def test_chat_routes_log_unexpected_errors_and_hide_raw_text(monkeypatch, caplog) -> None:
    async def boom_retrieve(**kwargs):
        del kwargs
        raise RuntimeError("secret-chroma-failure")

    monkeypatch.setattr(chat_routes, "retrieve", boom_retrieve)
    req = ChatRequest(question="What happened?", k=3, document_id="doc-1")

    with caplog.at_level(logging.ERROR), pytest.raises(HTTPException) as exc_info:
        asyncio.run(chat_routes.chat(req))
    assert exc_info.value.status_code == 500
    assert "secret-chroma-failure" not in str(exc_info.value.detail)
    assert any(
        "chat_retrieval" in rec.message and rec.exc_info is not None for rec in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.ERROR), pytest.raises(HTTPException) as stream_exc:
        asyncio.run(chat_routes.chat_stream(req))
    assert stream_exc.value.status_code == 500
    assert "secret-chroma-failure" not in str(stream_exc.value.detail)
    assert any(
        "chat_stream_retrieval" in rec.message and rec.exc_info is not None
        for rec in caplog.records
    )


def test_chat_generation_and_stream_log_unexpected_errors_and_hide_raw_text(
    monkeypatch, caplog
) -> None:
    candidate = {
        "document": "a.pdf",
        "document_id": "doc-1",
        "page": 1,
        "chunk_id": 0,
        "score": 0.9,
        "text": "Sample context.",
    }

    async def ok_retrieve(**kwargs):
        del kwargs
        return SearchResult([candidate], True, {})

    async def boom_gen(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("secret-openai-upstream-trace")

    monkeypatch.setattr(chat_routes, "retrieve", ok_retrieve)
    monkeypatch.setattr(chat_routes, "generate_grounded_answer", boom_gen)
    req = ChatRequest(question="What happened?", k=3, document_id="doc-1")

    with caplog.at_level(logging.ERROR), pytest.raises(HTTPException) as exc_info:
        asyncio.run(chat_routes.chat(req))
    assert exc_info.value.status_code == 500
    assert "secret-openai-upstream-trace" not in str(exc_info.value.detail)
    assert any(
        "chat_generation" in rec.message and rec.exc_info is not None for rec in caplog.records
    )

    # Also test unexpected error inside the SSE stream generator
    class BoomCompletions:
        async def create(self, **kwargs):
            del kwargs
            raise RuntimeError("secret-stream-failure")

    monkeypatch.setattr(
        generation,
        "resolve_endpoint",
        lambda job: SimpleNamespace(model="gpt-4o-mini"),
    )
    monkeypatch.setattr(
        generation,
        "get_client",
        lambda ep: SimpleNamespace(chat=SimpleNamespace(completions=BoomCompletions())),
    )

    async def collect_stream() -> list[str]:
        return [
            chunk
            async for chunk in generation.generate_grounded_stream(
                "What happened?", [candidate], reranked=True
            )
        ]

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        events = asyncio.run(collect_stream())

    joined = "".join(events)
    assert "secret-stream-failure" not in joined
    assert "event: error" in joined
    assert any(
        "chat_stream_generation" in rec.message and rec.exc_info is not None
        for rec in caplog.records
    )
