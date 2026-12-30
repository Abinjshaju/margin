"""Resolve OpenAI-compatible model providers independently for each job."""

import hashlib
import os
import re
from dataclasses import dataclass
from functools import cache
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from margin.errors import ServiceUnavailable


class ModelUnavailable(ServiceUnavailable):
    """Raised when an embedding or chat model endpoint is unreachable or overloaded."""


@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str | None
    api_key: str
    model: str


def get_model_name(job: Literal["embedding", "chat", "judge"]) -> str:
    """Resolve a model name without requiring credentials or creating clients."""
    if job not in ("embedding", "chat", "judge"):
        raise ValueError(f"Unknown model job: {job}")
    if job == "judge":
        return os.getenv("MARGIN_JUDGE_MODEL") or "openai/gpt-oss-120b"
    default = "text-embedding-3-small" if job == "embedding" else "gpt-4o-mini"
    return (
        os.getenv(f"MARGIN_{job.upper()}_MODEL")
        or os.getenv(f"OPENAI_{job.upper()}_MODEL")
        or default
    )


def resolve_endpoint(job: Literal["embedding", "chat", "judge"]) -> ModelEndpoint:
    """Read settings at call time and restrict default keys to their provider."""
    model = get_model_name(job)
    prefix = f"MARGIN_{job.upper()}"
    custom_url = os.getenv(f"{prefix}_BASE_URL") or None
    base_url = custom_url or ("https://api.groq.com/openai/v1" if job == "judge" else None)
    default_key = "GROQ_API_KEY" if job == "judge" else "OPENAI_API_KEY"
    provider_host = "api.groq.com" if job == "judge" else "api.openai.com"
    parsed = urlsplit(base_url) if base_url else None
    allow_default_key = not custom_url or (
        parsed is not None and parsed.scheme == "https" and parsed.hostname == provider_host
    )
    api_key = os.getenv(f"{prefix}_API_KEY")
    missing_key = f"{prefix}_API_KEY is not set"
    if allow_default_key:
        api_key = api_key or os.getenv(default_key)
        missing_key = f"{default_key} is not set"

    if not api_key and parsed and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
        api_key = "ollama"
    if not api_key:
        raise HTTPException(status_code=500, detail=missing_key)
    return ModelEndpoint(base_url=base_url, api_key=api_key, model=model)


@cache
def get_client(endpoint: ModelEndpoint) -> AsyncOpenAI:
    """Reuse a client for each resolved endpoint, including credential changes."""
    return AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key)


async def embed_texts(
    texts: list[str],
    kind: Literal["document", "query"],
    endpoint: ModelEndpoint | None = None,
) -> list[list[float]]:
    resolved = endpoint or resolve_endpoint("embedding")
    client = get_client(resolved)
    prefix = f"search_{kind}: " if resolved.model.split(":", 1)[0] == "nomic-embed-text" else ""
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), 100):
        try:
            response = await client.embeddings.create(
                model=resolved.model,
                input=[prefix + text for text in texts[start : start + 100]],
            )
        except (APIConnectionError, APITimeoutError) as exc:
            raise ModelUnavailable("Embedding model is unavailable") from exc
        except APIStatusError as exc:
            if exc.status_code in {401, 403, 404, 429} or exc.status_code >= 500:
                raise ModelUnavailable(
                    f"Embedding model is unavailable (HTTP {exc.status_code})"
                ) from exc
            raise
        embeddings.extend(item.embedding for item in response.data)
    return embeddings


def collection_name(model: str) -> str:
    """Keep the existing default index and isolate other embedding models."""
    if model == "nomic-embed-text:latest":
        model = "nomic-embed-text"
    if model == "text-embedding-3-small":
        return "margin_documents"
    if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", model) and len(model) <= 46:
        return f"margin_documents_{model}"
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    if not slug:
        digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
        return f"margin_documents__{digest}"
    bounded_slug = slug[:37].rstrip("-")
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:8]
    return f"margin_documents_{bounded_slug}_{digest}"
