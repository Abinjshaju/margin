# Basic RAG

This project is a minimal document-to-RAG question-answering app built with FastAPI and Chroma.

## Project structure

- `app/` contains the API package
  - `app/main.py` boots the FastAPI app
  - `app/routes/documents.py` handles uploads
  - `app/routes/chat.py` handles Q&A
  - `app/services/ingestion.py` extracts, chunks, embeds and stores documents
  - `app/services/retrieval.py` performs vector search
  - `app/services/generation.py` calls the LLM
- `frontend/index.html` contains a simple browser UI
- `docker/` is reserved for future Docker setup

## Environment setup

Create a local `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Then set your OpenAI API key.

## Run locally

```bash
uv sync
uv run uvicorn app.main:app --reload
```

or:

```bash
uv run basic-rag
```

## Endpoints

- `GET /health` returns app health
- `POST /documents` uploads a PDF and indexes it in Chroma
- `POST /chat` asks a question against the indexed documents

## Frontend

Open the demo frontend in the browser:

```text
frontend/index.html
```

Serve it with any static file server or open it directly in the browser.
