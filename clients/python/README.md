# margin-client

A small Python client and an MCP server for a running [Margin](https://github.com/Abinjshaju/margin), the citation-first question-answering engine. The client needs only `httpx`; the MCP server comes with the `mcp` extra.

```python
from margin_client import Margin

with Margin("http://localhost:8000", "margin_...") as margin:
    margin.add("handbook.pdf")
    print(margin.ask("How many days of leave do we get?").answer)
```

Installation, everything else it can do, and the MCP setup: [Connect a project or an AI agent](https://github.com/Abinjshaju/margin/blob/master/docs/connect.md).
