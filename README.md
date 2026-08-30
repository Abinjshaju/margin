# Margin

A high-performance, grounded document question-answering engine built with FastAPI, PyMuPDF4LLM layout parsing, ChromaDB + BM25 Hybrid Search, FlashRank cross-encoder reranking, and real-time SSE streaming.

## Features

- **Layout-Aware Ingestion**: Uses `pymupdf4llm` to preserve PDF page boundaries and extract Markdown tables and structural headers intact.
- **Hybrid Retrieval (Dense + BM25 via RRF)**: Blends OpenAI vector embeddings (`text-embedding-3-small`) and sparse keyword scores (`BM25Okapi`) via Reciprocal Rank Fusion.
- **Cross-Encoder Reranking**: Uses local CPU ONNX `FlashRank` (`ms-marco-MiniLM-L-12-v2`) for calibrated relevance ranking.
- **Strict Grounding & Inline Citations**: Answers enforce inline bracketed references (e.g. `[1]`, `[2]`) linked directly to source documents and page numbers.
- **Real-Time Token Streaming**: SSE streaming endpoint (`POST /chat/stream`) yielding instant citations followed by token-by-token generation.
- **React Document Workspace**: Interactive PDF viewer side-by-side with real-time streaming chat and evidence highlights.

## Project Structure

- `margin/` contains the core API package
  - `margin/main.py` boots the FastAPI app
  - `margin/models/schemas.py` defines Pydantic request/response schemas and `CitationReference`
  - `margin/routes/documents.py` handles PDF uploads and async indexing
  - `margin/routes/chat.py` handles grounded Q&A with citations and SSE streaming
  - `margin/services/ingestion.py` extracts Markdown tables, chunks, embeds, and persists in Chroma
  - `margin/services/retrieval.py` performs hybrid search (dense + BM25) and FlashRank cross-encoder reranking
  - `margin/services/generation.py` generates grounded answers and real-time streaming tokens
- `frontend/` is an independent Vite + React + TypeScript application
- `docker/` reserved for container deployment

## Environment Setup

Create a local `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Configure your OpenAI API credentials in `.env`:
```ini
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

## Run Locally

```bash
uv sync
uv run uvicorn margin.main:app --reload
```

or:

```bash
uv run margin
```

## Testing & Benchmark Evaluation

The project includes an automated test suite and a benchmark evaluation tool covering all 4 retrieval levels (Direct Fact Retrieval, Table Extraction, Multi-Hop Synthesis, and Technical Summarization) on [`data/sample_documents/TSLA-Q1-2026-Update.pdf`](file:///home/ben/Projects/test_projects/basic_rag/data/sample_documents/TSLA-Q1-2026-Update.pdf):

### Run Pytest Suite

```bash
uv run pytest
```

### Run Benchmark Evaluation CLI

```bash
uv run python eval_benchmark.py
```

This runs all 7 benchmark queries across the 4 complexity levels, validates exact entity extraction, verifies page grounding citations, and outputs a complete scorecard.

## Run the React Frontend

Keep FastAPI running on port 8000, then start Vite in another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. During local development, Vite proxies `/api/*` to FastAPI and removes the `/api` prefix. The backend remains API-only and does not serve or compile frontend assets.

For a production frontend build:

```bash
cd frontend
npm run build
```

Set `VITE_API_URL` at build time when the frontend and API are deployed on different origins. Otherwise the frontend uses `/api`.

