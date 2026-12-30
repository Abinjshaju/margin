# Docker notes

Docker Compose is Margin's supported runtime. The complete setup guide lives in [Getting started](../docs/getting-started.md); architecture and security details are in [Architecture](../docs/architecture.md) and [Security](../docs/security.md).

## Commands

```bash
cp .env.example .env
# Set OPENAI_API_KEY in .env

docker compose up --build -d
docker compose ps
docker compose logs -f
```

- Web app: `http://localhost:3000`
- API documentation: `http://localhost:8000/docs`

Both ports bind to host loopback by default. Postgres and Qdrant publish none.

```bash
# Keep all documents
docker compose down

# Delete the containers and every library, document and key
docker compose down -v
```

The web image uses Node only to build and runs Nginx. The API and the worker share one image, built with `uv`, that includes the reranker model. Every container runs unprivileged on a read-only file system.
