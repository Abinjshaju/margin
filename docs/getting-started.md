# Getting started

## Supported showcase path: Docker Compose

### Prerequisites

- Docker Engine with the `docker compose` plugin.
- An OpenAI API key with access to the configured embedding and chat models.
- Approximately 4 GB of free memory is a practical starting point for Docker, Chroma, PDF processing, and the local reranker.
- Internet access for image pulls, Python/npm packages during the first build, OpenAI requests, and the first FlashRank model download.

### Configure

```bash
cp .env.example .env
```

Required:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Authenticates embedding and chat requests |

Optional:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embeds PDF chunks and questions |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Generates grounded answers |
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

Existing documents indexed under earlier defaults keep their stored passages and must be uploaded again to use the new `tokens-384` chunking.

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
