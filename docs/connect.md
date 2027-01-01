# Connect a project or an AI agent

You need a running Margin ([Getting started](getting-started.md)) and Python 3.11 or newer for the client.

## 1. Give the project a library and a key

In the Margin folder:

```bash
docker compose exec api margin library create my-project
docker compose exec api margin key create my-project --write
```

The second command prints the key once. A key opens one library and nothing else, so give every project its own.

## 2. Ask from Python

In the project:

```bash
pip install "margin-client @ git+https://github.com/Abinjshaju/margin#subdirectory=clients/python"
export MARGIN_KEY=margin_...
export MARGIN_URL=http://localhost:8000
```

```python
from margin_client import Margin

with Margin.from_env() as margin:
    margin.add("handbook.pdf")  # PDF, .txt or .md; waits until it can be searched
    answer = margin.ask("How many days of leave do we get?")

print(answer.answer)
for source in answer.citations:
    print(f"[{source.source_id}] {source.document}, page {source.page}: {source.snippet}")
```

The numbers in the text, like `[1]`, match `source_id`. `answer.answered` is `False` when the documents did not hold the answer.

### Other things it can do

| Call | What it does |
| --- | --- |
| `margin.stream(question)` | The answer while it is written: `with margin.stream(q) as s: for text in s: ...`; `s.citations` is there first |
| `margin.search(question)` | The matching passages, without a written answer |
| `margin.ask(question, document_ids=[...])` | Only the named documents; also for `search` and `stream` |
| `margin.ask(question, filter={"metadata": {"team": "hr"}})` | Only documents with that metadata, or `updated_after`/`updated_before`; also for `search` and `stream` |
| `margin.ask(question, fresh=True)` | A new answer even if the same question was answered before |
| `margin.add(file, access=["finance"])` | Visible only to keys of that [access group](api-reference.md#access-groups) |
| `margin.add(file, source_id="ticket-1")` | Sending the same `source_id` again replaces the document |
| `margin.add(b"...", filename="note.md")` | Content from memory instead of a file |
| `margin.upload(...)`, `margin.wait(job_id)` | The two halves of `add`, to send many files first and wait later |
| `margin.documents()`, `margin.document(id)` | All documents, or one, with its status |
| `margin.download(id)`, `margin.delete(id)` | The original file; removal |

Everything that goes wrong is a `MarginError`. `ApiError` carries the `status`, `code` and `request_id`, `ImportFailed` says why a file could not be read, `ImportTimeout` means it is still being imported, and `MarginUnreachable` means nothing answered. Only waiting tries again by itself.

An answer can take a minute with a local model. In an async program, use `await asyncio.to_thread(margin.ask, question)`.

## 3. Ask from an AI agent (MCP)

The same package has an MCP server with three tools: `ask_library`, `search_library` and `list_documents`. They can't add, change or delete anything. Give the agent a key without `--write` all the same:

```bash
docker compose exec api margin key create my-project
```

For Claude Code, with [uv](https://docs.astral.sh/uv/) installed:

```bash
claude mcp add margin -e MARGIN_KEY=margin_... -e MARGIN_URL=http://localhost:8000 -- \
  uvx --from "margin-client[mcp] @ git+https://github.com/Abinjshaju/margin#subdirectory=clients/python" margin-mcp
```

Most other MCP clients take the same thing as JSON:

```json
{
  "mcpServers": {
    "margin": {
      "command": "uvx",
      "args": [
        "--from",
        "margin-client[mcp] @ git+https://github.com/Abinjshaju/margin#subdirectory=clients/python",
        "margin-mcp"
      ],
      "env": {"MARGIN_KEY": "margin_...", "MARGIN_URL": "http://localhost:8000"}
    }
  }
}
```

The key is then stored in that client's settings file. Whatever the tools return is sent to the model behind the agent, so don't connect a hosted agent to a library that must stay private.

## From another language

Use the [HTTP API](api-reference.md) directly; the client does nothing that it can't.
