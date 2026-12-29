# Getting started

## Supported showcase path: Docker Compose

### Prerequisites

- Docker Engine with the `docker compose` plugin.
- An OpenAI API key (for the default OpenAI provider) or a local/OpenAI-compatible endpoint configured via `MARGIN_*` settings.
- Approximately 4 GB of free memory is a practical starting point for Docker, Chroma, PDF processing, and the local reranker.
- Internet access for image pulls, Python/npm packages during the first build, remote provider requests (when using OpenAI), and the first FlashRank model download.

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
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Generates grounded answers |
| `MARGIN_EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Overrides the embedding provider base URL (e.g., local Ollama) |
| `MARGIN_EMBEDDING_API_KEY` | `OPENAI_API_KEY` (on `api.openai.com`) | Overrides the embedding provider API key |
| `MARGIN_EMBEDDING_MODEL` | `OPENAI_EMBEDDING_MODEL` | Overrides the embedding model ID |
| `MARGIN_CHAT_BASE_URL` | `https://api.openai.com/v1` | Overrides the chat provider base URL |
| `MARGIN_CHAT_API_KEY` | `OPENAI_API_KEY` (on `api.openai.com`) | Overrides the chat provider API key |
| `MARGIN_CHAT_MODEL` | `OPENAI_CHAT_MODEL` | Overrides the chat model ID |
| `MARGIN_PROMPT_TOKENS` | `12500` | Prompt token budget for the default context expansion (local models need ~16,384 context or a lower value) |
| `MARGIN_PLAN_REASONING_EFFORT` | unset | Reasoning effort sent during the default search-in-steps planning call (set to `none` for local thinking models) |
| `MARGIN_CORS_ORIGINS` | localhost ports 3000 and 5173 | Direct-browser FastAPI origins for development |
| `MARGIN_DATA_DIR` | `data` | Runtime storage root for Chroma |

Never commit `.env`. It is excluded from Git and Docker build contexts.

### Start

```bash
docker compose up --build -d
docker compose ps
```

Expected services:

| Service | Local address | Role |
| --- | --- | --- |
| Frontend | `http://localhost:3000` | React application and `/api` reverse proxy |
| Backend | `http://localhost:8000` | FastAPI and local OpenAPI documentation |

Both ports bind to `127.0.0.1`, so they are not exposed on every host network interface by default.

### First use

1. Open `http://localhost:3000`.
2. Upload a text-readable PDF no larger than 25 MB.
3. Wait for extraction, embedding, and indexing.
4. Ask a question.
5. Click an inline citation or source badge to open its PDF page and highlight matching evidence.

The browser retains the original PDF only for the current page session. Chroma persists extracted chunks, metadata, and embeddings in the `margin_chroma_data` Docker volume.

### Inspect and stop

```bash
docker compose logs -f
docker compose down
```

`docker compose down` preserves indexed data. To delete the local vector store:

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
docker compose build frontend
docker compose up -d --no-deps frontend
```

See [Development](development.md) for faster hot-reload workflows.
