# Deployment on a private server

One small server can run Margin for several projects over a private network such as Tailscale. Read the [security model](security.md) first: Margin is not ready for the public internet.

## What you need

- 2 CPU cores, 2 GB of free memory and up to 40 GB of disk for Margin.
- Docker with Compose 2.20 or newer.
- An OpenAI-compatible model server for embeddings and answers. It can be another computer, and it uses its own memory.

## Install

Follow [Getting started](getting-started.md), and add these to `.env` before the first start:

```ini
# The server's private address, never 0.0.0.0. Docker's ports bypass most host firewalls.
MARGIN_BIND_ADDRESS=100.64.0.10
# Letters and digits only
MARGIN_POSTGRES_PASSWORD=choose-a-long-one
```

If the address belongs to Tailscale, start Docker after it: a container can't bind an address that does not exist yet, and Compose does not try again.

Check from another device that the web app (port 3000) and the API (port 8000) answer on the private address, and that nothing answers on the public one.

## Connect a project

Give each project its own library and key:

```bash
docker compose exec api margin library create project-a
docker compose exec api margin key create project-a --write
```

```bash
export MARGIN=http://100.64.0.10:8000 KEY=<the printed key>

curl -H "Authorization: Bearer $KEY" -F file=@handbook.pdf -F source_id=handbook $MARGIN/v1/documents
curl -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"question": "How many days of leave do we get?"}' $MARGIN/v1/answers
```

Uploading again with the same `source_id` replaces the document. The [API reference](api-reference.md) has every route.

## Limits

| Service | Memory |
| --- | ---: |
| Qdrant | 850 MB |
| API, with the reranker | 500 MB |
| Postgres | 350 MB |
| Worker | 250 MB |
| Web | 50 MB |

No service may use swap. Uploads stop with a clear error when Margin uses 40 GB (`MARGIN_MAX_DISK_GB`) or less than 2 GB of the disk is free (`MARGIN_MIN_FREE_DISK_GB`).

`scripts/measure_stack.py` loads a running stack with 200 invented documents, 50 searches and 40 answers, and prints times, peak memory, restarts and memory kills. Give it a new library:

```bash
docker compose exec api margin library create measure
export MARGIN_BENCHMARK_KEY=$(docker compose exec -T api margin key create measure --write)
uv run --group evals python scripts/measure_stack.py
```

Measured on 30 December 2026 on a laptop, with an 8B model (`gemma4`, Q4) and `nomic-embed-text` on a separate Mac mini:

| | Result |
| --- | ---: |
| Peak memory, all services | 654 MB |
| Peak memory, API | 292 MB |
| Import | 2.0 documents per second |
| Search, median | 1.5 s |
| Answer, median, one at a time | 33 s |
| Answer, median, two at a time | 62 s |

Nothing was restarted or killed. With two questions at once, two of the 40 answers used one search instead of several, because the busy model did not plan the searches within 10 seconds. The invented documents are short, so this shows that the stack holds up under load, not how good the answers are. Long passages take longer to rerank, and a large library needs more memory in Qdrant and Postgres.

## Update

```bash
git pull
docker compose up --build -d
```

Database changes are applied at the start. Documents stay in the volumes `margin_postgres`, `margin_qdrant` and `margin_files`; there are no backups yet, so keep the original files in the projects they came from.
