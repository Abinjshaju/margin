# Contributing to Margin

Margin is licensed under the [Apache License 2.0](LICENSE), and this file is the contribution policy; well-scoped improvements are welcome.

## Before opening a change

- Read the [architecture](docs/architecture.md), [security model](docs/security.md), and [testing guide](docs/testing.md).
- Keep changes focused. Separate retrieval experiments, UI changes, infrastructure changes, and documentation changes when practical.
- Do not include real API keys, private PDFs, database files, model caches, or local `.env` files.

## Local workflow

```bash
cp .env.example .env
uv sync
cd frontend && npm ci && cd ..
```

If you also plan to run the Stage 1 evaluation scripts (`python -m evals ...` or `tests/evals`), install the evaluation extra (PyArrow):

```bash
uv sync --frozen --group evals
```

Run fast checks:

```bash
uv run pytest tests/test_security_boundaries.py tests/test_core_behaviors.py
cd frontend && npm test && npm run build
docker compose config --quiet
```

The full RAG benchmark asks a running Margin, needs `MARGIN_BENCHMARK_KEY`, and spends API credits with a paid provider (see [Testing](docs/testing.md#live-rag-benchmark)):

```bash
uv run --group evals pytest tests/test_rag_benchmark.py
uv run --group evals python eval_benchmark.py
```

## Pull request expectations

- Explain the problem and why the chosen approach fits Margin.
- Identify behavior, API, security, cost, or data-migration effects.
- Include tests proportional to the change.
- Update public documentation in the same change.
- Report benchmark model names and results; do not describe model-dependent results as deterministic.
- Keep citation provenance intact and test page references when changing retrieval or chunking.
