# Troubleshooting

## Compose fails because `.env` is missing

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY`, then run Compose again.

## Backend is unhealthy

```bash
docker compose logs --tail=200 backend
curl http://localhost:8000/health
```

Common causes: dependency build failure, port 8000 already in use, an unreadable volume, or an old image after package renaming.

## Frontend is unhealthy but loads in a browser

Verify the health check uses `http://127.0.0.1/`, rebuild, and recreate:

```bash
docker compose build frontend
docker compose up -d --no-deps frontend
```

## Port already in use

Stop local Vite/Uvicorn processes before Compose, or stop the conflicting container. The supported ports are 3000, 5173 for Vite, and 8000.

## Upload returns 400

- Confirm the file ends in `.pdf`.
- Confirm it is 25 MB or smaller.
- Confirm it starts with a valid PDF header and is not merely renamed.
- Margin does not OCR image-only scans.
- Corrupted, encrypted, or unsupported PDFs may fail parsing.

## PDF indexes but the preview cannot be rendered

Rebuild the frontend image first so its Nginx configuration serves PDF.js's `.mjs` worker as `application/javascript`:

```bash
docker compose build frontend
docker compose up -d --no-deps frontend
```

If the browser cached an earlier response with the wrong MIME type, reload without cache or open a fresh local browser session. With `X-Content-Type-Options: nosniff`, serving the module worker as `application/octet-stream` correctly causes the browser to reject it.

## First question is slow

FlashRank downloads and initializes `ms-marco-MiniLM-L-12-v2` on first use. Subsequent queries in the same container should be faster. Recreating containers may lose the cache because no dedicated model-cache volume is configured.

## Answers have no useful context

- Confirm the frontend is sending the current `document_id`.
- Inspect source snippets and pages.
- Check whether the PDF extraction contains readable text.
- Try an exact entity phrase to distinguish dense-retrieval failure from extraction failure.
- Run the benchmark with the documented model configuration.

## Citation opens the right page but does not highlight

Highlighting compares the extraction snippet with PDF.js text-layer fragments. Scans, ligatures, unusual font encoding, table segmentation, and layout differences can prevent a match. Page navigation remains authoritative; highlights are a convenience layer.

## Streaming arrives all at once

Confirm requests go through the Nginx `/api/` location and that `proxy_buffering off` and `proxy_cache off` remain configured. Other proxies between browser and Nginx can reintroduce buffering.

## Reset indexed documents

```bash
docker compose down -v
docker compose up -d
```

This deletes all indexed chunks and embeddings in the named volume.

## Benchmark appears stuck

The live benchmark performs multiple OpenAI calls and local reranking. Check network access, OpenAI quota, backend logs, and first-use model download. Use the fast boundary test when model calls are not intended.
