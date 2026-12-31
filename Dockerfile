# Build the virtual environment and fetch the reranker model
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# A layer of its own, so code changes don't download the model again
COPY margin/services/ranker.py /tmp/ranker.py
RUN cd /tmp && MARGIN_MODEL_DIR=/app/models /app/.venv/bin/python -c \
    "from ranker import get_flashrank_ranker; get_flashrank_ranker()"

COPY margin/ margin/
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# The API and the worker run from the same small image
FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app
RUN groupadd -g 10001 margin && useradd -u 10001 -g margin -s /usr/sbin/nologin -M marginuser

COPY --from=builder /app /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MARGIN_MODEL_DIR=/app/models \
    MARGIN_DATA_DIR=/app/data

# A new volume takes over the owner of this folder
RUN mkdir /app/data && chown marginuser:margin /app/data

USER marginuser
EXPOSE 8000
CMD ["margin", "serve"]
