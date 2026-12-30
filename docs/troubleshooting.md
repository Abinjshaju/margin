# Troubleshooting

## Compose fails because `.env` is missing

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY`, then run Compose again.

## The API or the worker does not start

```bash
docker compose ps
docker compose logs --tail=50 api worker
curl http://localhost:8000/ready
```

The last log line names the cause:

- *Postgres is not reachable* after you changed `MARGIN_POSTGRES_PASSWORD`: Postgres keeps the password of its first start. Put the old one back, or delete all data with `docker compose down -v`.
- *Embedding model*: the stored vectors were made with another model. Set the previous one again, or start with empty volumes and import the documents again.
- Port 8000 or 3000 is already in use.

## An upload stays queued or fails

`docker compose logs worker` shows what the worker is doing. While the embedding model can't be reached, imports wait and continue by themselves. A failed import gives its reason in the web app and in `GET /v1/jobs/<id>`.

## The web app is unhealthy but loads in a browser

Rebuild and recreate it:

```bash
docker compose build web
docker compose up -d --no-deps web
```

## Port already in use

Stop local Vite/Uvicorn processes before Compose, or stop the conflicting container. The supported ports are 3000, 5173 for Vite, and 8000.

## Upload returns 400

- Confirm the file ends in `.pdf`, `.txt` or `.md`.
- Confirm it is 25 MB or smaller.
- Confirm a PDF starts with a valid PDF header and is not merely renamed; text files must be UTF-8.
- Margin does not OCR image-only scans.
- Corrupted, encrypted, or unsupported PDFs may fail parsing.

## PDF indexes but the preview cannot be rendered

Rebuild the web image first so its Nginx configuration serves PDF.js's `.mjs` worker as `application/javascript`:

```bash
docker compose build web
docker compose up -d --no-deps web
```

If the browser cached an earlier response with the wrong MIME type, reload without cache or open a fresh local browser session. With `X-Content-Type-Options: nosniff`, serving the module worker as `application/octet-stream` correctly causes the browser to reject it.

## Answers are slow

Most of the time goes to the model that plans the search and writes the answer. The reranker is part of the image, so nothing is downloaded on the first question.

## Answers have no useful context

- Confirm the document is ready and the key belongs to its library.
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

This deletes every library, document and key.

## Benchmark appears stuck

The live benchmark performs multiple OpenAI calls and local reranking. Check network access, OpenAI quota and the `api` and `worker` logs. Use the fast boundary test when model calls are not intended.
