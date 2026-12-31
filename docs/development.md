# Development guide

## Tooling

- Python 3.11 or newer.
- `uv` for Python environments, locking, and commands.
- Node.js and npm for the React application.
- Docker Compose for integrated verification.

## Backend development

```bash
cp .env.example .env
uv sync
uv run uvicorn margin.main:app --reload
```

For Stage 1 evaluation tools (which require PyArrow), install the optional `evals` group separately:

```bash
uv sync --frozen --group evals
```

Useful addresses:

- Health: `http://localhost:8000/health`
- OpenAPI UI: `http://localhost:8000/docs`

The root `main.py` is a thin compatibility entrypoint. The installable package and all domain code live under `margin/`; `pyproject.toml` explicitly configures uv's flat package layout.

Python checks use Ruff rules `E, F, I, B, UP, SIM, C901` with a 100-character
line limit, and strict mypy for `margin/`. Missing stubs are ignored only for
the named third-party packages that do not provide them.

```bash
.venv/bin/ruff check .
.venv/bin/mypy margin evals eval_benchmark.py scripts/generate_synthetic_fixture.py
```

## Frontend development

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` to `127.0.0.1:8000` and removes the prefix.

Key files:

- `src/App.tsx`: the key screen or the library session.
- `src/components/LibrarySession.tsx`: everything loaded with one key: which screen, open document, search filter.
- `src/api.ts`: all HTTP/SSE communication.
- `src/components/LibraryScreen.tsx`: the document list, uploads, deletion and the question box.
- `src/hooks/`: `useLibrary` (list and polling), `useUploads` (upload queue), `useAsk` (answers), `useOriginal` (preview file).
- `src/library.ts`, `src/scope.ts`: list and search filter rules without React.
- `src/components/PdfWorkspace.tsx`: PDF.js rendering and evidence highlights.
- `src/components/ChatWorkspace.tsx`: Markdown answers and citation controls.
- `src/types.ts`: frontend mirror of relevant Pydantic contracts.

Do not duplicate API calls across components; keep the boundary in `api.ts`.

## Python client development

`clients/python` is a package of its own, so a project that connects does not install the engine.

```bash
cd clients/python
uv sync --all-extras
uv run ruff check . && uv run mypy src tests && uv run pytest -q
```

`tests/integration/test_client.py` in the main test suite runs the same client against the real API.

## Integrated Docker development

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f web api worker
```

Source is copied into images; Compose does not mount source for hot reload. Rebuild the changed service.

## Where to make common changes

| Change | Primary files | Also review |
| --- | --- | --- |
| Upload validation | `margin/api/upload.py`, `margin/imports/validation.py` | Nginx body limit, tests, security docs |
| Request/response field | `margin/api/schemas.py` | Routes, `frontend/src/types.ts`, `clients/python/src/margin_client/models.py`, API docs |
| New route | `margin/api/` | `tests/integration/test_isolation.py`, API docs |
| Retrieval logic | `margin/services/search/` | `retrieval.py` application wrapper, retrieval docs, latency/cost |
| Model settings and embeddings | `margin/services/providers.py` | Provider tests, configuration docs |
| Vector persistence | `margin/services/search/qdrant_index.py` | `search/collections.py`, security docs |
| PDF extraction | `margin/reading/pdf.py` | `tests/reading/test_pdf.py`, page metadata, ingestion, citation tests |
| Prompt/citations | `margin/services/generation.py` | Markdown renderer, benchmark assertions |
| Streaming protocol | `margin/services/generation.py`, `margin/api/answers.py` | `frontend/src/api.ts`, Nginx buffering |
| PDF highlighting | `PdfWorkspace.tsx` | Citation snippet contract |
| Container startup | Dockerfiles/Compose | health checks, getting-started docs |

## Dependency changes

Python:

```bash
uv add package-name
uv lock
```

Frontend:

```bash
cd frontend
npm install package-name
```

Commit both manifest and lockfile changes. Rebuild the relevant Docker image.

## Documentation discipline

Public architectural knowledge belongs in `README.md`, `AGENTS.md`, or `docs/`. Private conversation summaries and decision chronology belong in ignored `private-docs/`. Do not make public docs depend on that private directory.
