# Getting started

## Supported showcase path: Docker Compose

### Prerequisites

- Docker Engine with the `docker compose` plugin.
- An OpenAI API key (for the default OpenAI provider) or a local/OpenAI-compatible endpoint configured via `MARGIN_*` settings.
- 2 GB of free memory: the five services are limited to 2,000 MB together. A local model server needs its own memory on top.
- Internet access for the first build, and for model calls when you use a remote provider.

### Configure

```bash
cp .env.example .env
```

Required for the default OpenAI provider (when using local or custom OpenAI-compatible endpoints, configure `MARGIN_EMBEDDING_*` and `MARGIN_CHAT_*` instead; see [`.env.example`](../.env.example) and [Model providers](architecture.md#model-providers)):

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Authenticates default OpenAI embedding and chat requests |

Optional:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embeds PDF chunks and questions |
| `OPENAI_CHAT_MODEL` | `gpt-6-luna` | Generates grounded answers |
| `MARGIN_EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Overrides the embedding provider base URL (e.g., local Ollama) |
| `MARGIN_EMBEDDING_API_KEY` | `OPENAI_API_KEY` (on `api.openai.com`) | Overrides the embedding provider API key |
| `MARGIN_EMBEDDING_MODEL` | `OPENAI_EMBEDDING_MODEL` | Overrides the embedding model ID |
| `MARGIN_CHAT_BASE_URL` | `https://api.openai.com/v1` | Overrides the chat provider base URL |
| `MARGIN_CHAT_API_KEY` | `OPENAI_API_KEY` (on `api.openai.com`) | Overrides the chat provider API key |
| `MARGIN_CHAT_MODEL` | `OPENAI_CHAT_MODEL` | Overrides the chat model ID |
| `MARGIN_PROMPT_TOKENS` | `12500` | Prompt token budget for the default context expansion (local models need ~16,384 context or a lower value) |
| `MARGIN_PLAN_REASONING_EFFORT` | unset | Reasoning effort sent during the default search-in-steps planning call (set to `none` for local thinking models) |
| `MARGIN_CORS_ORIGINS` | localhost ports 3000 and 5173 | Direct-browser FastAPI origins for development |
| `MARGIN_POSTGRES_PASSWORD` | `margin` | Database password, letters and digits only. Set it before the first start: Postgres keeps the first one |
| `MARGIN_BIND_ADDRESS` | `127.0.0.1` | Address the web app and the API listen on; see [Deployment](deployment.md) |

A model server on your own computer, such as Ollama, is `host.docker.internal` inside the containers, and needs an explicit key (any text for Ollama):

```ini
MARGIN_EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
MARGIN_EMBEDDING_API_KEY=ollama
MARGIN_EMBEDDING_MODEL=nomic-embed-text
MARGIN_CHAT_BASE_URL=http://host.docker.internal:11434/v1
MARGIN_CHAT_API_KEY=ollama
MARGIN_CHAT_MODEL=margin-gemma4
MARGIN_PLAN_REASONING_EFFORT=none
```

`margin-gemma4` is `gemma4` with room for a longer prompt. Create it once, in the Margin folder:

```bash
ollama pull nomic-embed-text
ollama pull gemma4
ollama create margin-gemma4 -f evals/Modelfile
```

Settings for the response cache, a fallback model and time limits are in [Operations](operations.md#response-cache).

Choose the embedding model before importing documents; changing it later means importing everything again. It must return 768 numbers per text, as `nomic-embed-text` does. Margin asks OpenAI's `text-embedding-3` models for that size.

Never commit `.env`. It is excluded from Git and Docker build contexts.

### Start

```bash
docker compose up --build -d
docker compose ps
```

Expected services:

| Service | Local address | Role |
| --- | --- | --- |
| `web` | `http://localhost:3000` | React application and `/api` reverse proxy |
| `api` | `http://localhost:8000` | FastAPI and API documentation at `/docs` |
| `worker` | none | Reads, embeds and deletes documents in the background |
| `postgres` | none | Libraries, keys, documents, passages and jobs |
| `qdrant` | none | Vectors for search |

Both ports bind to `127.0.0.1`, so they are not exposed on every host network interface by default.

### Create a library and a key

Every document belongs to a library, and a key opens exactly one library:

```bash
docker compose exec api margin library create my-library
docker compose exec api margin key create my-library --write
```

The second command prints the key once. Keep it: Margin stores only its hash. Leave out `--write` for a key that can search and ask but not add or delete.

### First use

1. Open `http://localhost:3000` and enter the key.
2. Choose **Upload**, or drop files on the page: PDF, text or Markdown, up to 25 MB each. Every file shows its progress, or why it failed.
3. Ask a question once a document is ready. It searches the whole library.
4. To narrow the search, use **Searching: all documents** under the question. Opening a document from the list also limits questions to it.
5. Click a citation or source to open its document at the cited page with the evidence highlighted.

The browser keeps the preview of the open document only until the page is reloaded; the document itself stays in the library. To import a whole folder, see [Operations](operations.md#bulk-folder-import).

### Inspect and stop

```bash
docker compose logs -f
docker compose down
```

`docker compose down` keeps all documents. To delete every library, document and key:

```bash
docker compose down -v
```

That volume deletion is irreversible unless it was backed up.

## Rebuild after source changes

```bash
docker compose up --build -d
```

Rebuild one service when only one side changed:

```bash
docker compose build web
docker compose up -d --no-deps web
```

See [Development](development.md) for faster hot-reload workflows.
