# Docker notes

Docker Compose is Margin's supported showcase runtime. The complete setup guide lives in [Getting started](../docs/getting-started.md); architecture and security details are in [Architecture](../docs/architecture.md) and [Security](../docs/security.md).

## Commands

```bash
cp .env.example .env
# Set OPENAI_API_KEY in .env

docker compose up --build -d
docker compose ps
docker compose logs -f
```

- Frontend: `http://localhost:3000`
- Backend docs: `http://localhost:8000/docs`

Both published ports bind to host loopback by default.

```bash
# Preserve the Chroma volume
docker compose down

# Delete containers and indexed vector data
docker compose down -v
```

The frontend image uses Node only as a build stage and Nginx at runtime. The backend image uses `uv` only as a build stage and runs Uvicorn as an unprivileged user.
