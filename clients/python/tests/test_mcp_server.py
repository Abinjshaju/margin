"""What an AI agent sees, through a real MCP client."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import anyio
import httpx
from conftest import FakeMargin
from mcp.client.client import Client
from mcp_types import CallToolResult, ListToolsResult

from margin_client import Margin
from margin_client.mcp_server import create_server


def call(margin: Margin, tool: str, **arguments: Any) -> CallToolResult:
    async def run() -> CallToolResult:
        async with Client(create_server(margin)) as client:
            return await client.call_tool(tool, arguments)

    return anyio.run(run)


def test_every_tool_only_reads(margin: Margin) -> None:
    async def run() -> ListToolsResult:
        async with Client(create_server(margin)) as client:
            return await client.list_tools()

    tools = {tool.name: tool for tool in anyio.run(run).tools}

    assert set(tools) == {"ask_library", "search_library", "list_documents"}
    for tool in tools.values():
        assert tool.annotations is not None and tool.annotations.read_only_hint
        assert tool.description
        assert tool.input_schema["additionalProperties"] is False


def test_ask_gives_exactly_what_the_api_gave(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    fake.reply(answer)

    result = call(margin, "ask_library", question="When?", document_ids=["doc-1"])

    assert not result.is_error
    assert result.structured_content == answer
    assert fake.body() == {"question": "When?", "document_ids": ["doc-1"], "limit": 8}


def test_an_agent_can_limit_a_search_by_metadata(
    fake: FakeMargin, margin: Margin, answer: dict[str, Any]
) -> None:
    fake.reply(answer)
    call(margin, "ask_library", question="When?", metadata={"team": "sales"})
    assert fake.body()["filter"] == {"metadata": {"team": "sales"}}


def test_search_gives_the_passages(fake: FakeMargin, margin: Margin) -> None:
    passage = {
        "document_id": "doc-1",
        "version_id": "version-1",
        "document": "plan.pdf",
        "page": 2,
        "passage": 4,
        "score": 0.9,
        "text": "In May.",
        "source_url": None,
    }
    found = {"passages": [passage], "reranked": True, "keyword_only": False, "cached": None}
    fake.reply(found)

    result = call(margin, "search_library", question="When?", limit=3)

    assert result.structured_content == found


def test_documents_are_listed_with_the_next_page(
    fake: FakeMargin, margin: Margin, document: Callable[..., dict[str, Any]]
) -> None:
    fake.reply({"items": [document()], "next_cursor": "more"})

    result = call(margin, "list_documents", status="ready")

    assert result.structured_content == {
        "documents": [
            {
                "id": "doc-1",
                "filename": "plan.txt",
                "status": "ready",
                "pages": 1,
                "source_url": None,
            }
        ],
        "next_cursor": "more",
    }


def test_the_agent_reads_why_it_failed(fake: FakeMargin, margin: Margin) -> None:
    body = {"code": "not_found", "message": "Document not found", "request_id": "req-1"}
    fake.reply(httpx.Response(404, json=body))

    result = call(margin, "ask_library", question="When?", document_ids=["gone"])

    assert result.is_error
    assert "Document not found (request req-1)" in str(result.content)


def test_a_misspelled_filter_is_refused_and_not_ignored(fake: FakeMargin, margin: Margin) -> None:
    for tool in ("ask_library", "search_library"):
        result = call(margin, tool, question="When?", document_id="doc-1")

        assert result.is_error
        assert "Unknown argument: document_id" in str(result.content)
    assert fake.requests == []


def test_the_command_says_that_the_key_is_missing() -> None:
    environment = {name: value for name, value in os.environ.items() if name != "MARGIN_KEY"}
    command = [sys.executable, "-c", "from margin_client.mcp_server import main; main()"]

    run = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)

    assert run.returncode == 1
    assert "MARGIN_KEY is missing" in run.stderr
    assert run.stdout == ""
