"""Resolve OpenAI-compatible model providers independently for each job."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from openai import APIError, APIStatusError, AsyncOpenAI, Omit, omit

from margin.errors import ServiceUnavailable

# Numbers per embedding; every stored vector has this size.
VECTOR_SIZE = 768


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
    default = "text-embedding-3-small" if job == "embedding" else "gpt-6-luna"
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


# GPT-6 models that can answer without reasoning first; the others need at least "low".
_REASONING_OPTIONAL = frozenset({"gpt-6-luna", "gpt-6-sol", "gpt-6.1-terra"})


def chat_settings(
    model: str,
    temperature: float,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Return sampling, reasoning and length settings in the form the model accepts.

    OpenAI's GPT-6 models refuse a temperature while they reason, and name the limit anew.
    """
    gpt6 = model.startswith("gpt-6")
    if gpt6 and not reasoning_effort:
        reasoning_effort = "none" if model in _REASONING_OPTIONAL else "low"
    settings: dict[str, Any] = {}
    if reasoning_effort:
        settings["reasoning_effort"] = reasoning_effort
    if not gpt6 or reasoning_effort == "none":
        settings["temperature"] = temperature
    if max_output_tokens is not None:
        settings["max_completion_tokens" if gpt6 else "max_tokens"] = max_output_tokens
    return settings


@cache
def get_client(endpoint: ModelEndpoint) -> AsyncOpenAI:
    """Reuse a client for each resolved endpoint, including credential changes."""
    return AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key)


_OUTAGE_STATUSES = frozenset({401, 403, 404, 429})


@contextmanager
def model_errors(role: str) -> Iterator[None]:
    """Turn an unreachable, refusing or overloaded model into ModelUnavailable."""
    try:
        yield
    except APIStatusError as exc:
        if exc.status_code in _OUTAGE_STATUSES or exc.status_code >= 500:
            raise ModelUnavailable(f"{role} is unavailable (HTTP {exc.status_code})") from exc
        raise
    # APIError also covers connection errors and an error frame inside a stream;
    # httpx errors surface unwrapped when a stream breaks while being read.
    except (APIError, httpx.HTTPError) as exc:
        raise ModelUnavailable(f"{role} is unavailable") from exc


def _requested_size(model: str) -> int | Omit:
    """Ask models that can shorten their vectors for the size the index stores."""
    return VECTOR_SIZE if model.startswith("text-embedding-3") else omit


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
        with model_errors("Embedding model"):
            response = await client.embeddings.create(
                model=resolved.model,
                input=[prefix + text for text in texts[start : start + 100]],
                dimensions=_requested_size(resolved.model),
            )
        embeddings.extend(item.embedding for item in response.data)
    return embeddings
