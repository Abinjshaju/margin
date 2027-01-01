"""Resolve OpenAI-compatible model providers independently for each job."""

import asyncio
import os
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cache, partial
from importlib import import_module
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import httpx
import openai
from fastapi import HTTPException
from openai import APIError, APIStatusError, AsyncOpenAI, AsyncStream, Omit, omit

from margin.errors import ServiceUnavailable
from margin.services.resilience import CircuitBreaker

T = TypeVar("T")

# Newer versions of the OpenAI client run on httpx2, whose errors are not httpx errors.
_CONNECTION_ERRORS: tuple[type[Exception], ...] = (APIError, httpx.HTTPError, TimeoutError)
with suppress(ImportError):
    _CONNECTION_ERRORS += (import_module("httpx2").HTTPError,)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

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

    if not api_key and parsed and parsed.hostname in _LOOPBACK_HOSTS:
        api_key = "ollama"
    if not api_key:
        raise HTTPException(status_code=500, detail=missing_key)
    return ModelEndpoint(base_url=base_url, api_key=api_key, model=model)


def resolve_fallback_endpoint() -> ModelEndpoint | None:
    """The model that answers while the chat model is down, if one is configured."""
    model = os.getenv("MARGIN_FALLBACK_CHAT_MODEL")
    if not model:
        return None
    base_url = os.getenv("MARGIN_FALLBACK_CHAT_BASE_URL") or None
    api_key = os.getenv("MARGIN_FALLBACK_CHAT_API_KEY")
    parsed = urlsplit(base_url) if base_url else None
    if not api_key and (
        parsed is None or (parsed.scheme == "https" and parsed.hostname == "api.openai.com")
    ):
        api_key = os.getenv("OPENAI_API_KEY")
    if not api_key and parsed and parsed.hostname in _LOOPBACK_HOSTS:
        api_key = "ollama"
    if not api_key:
        raise HTTPException(status_code=500, detail="MARGIN_FALLBACK_CHAT_API_KEY is not set")
    return ModelEndpoint(base_url=base_url, api_key=api_key, model=model)


def chat_endpoints() -> list[ModelEndpoint]:
    """Where to ask for an answer, in order of preference."""
    fallback = resolve_fallback_endpoint()
    primary = resolve_endpoint("chat")
    return [primary] if fallback is None or fallback == primary else [primary, fallback]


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


DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_MAX_RETRIES = 2
CONNECT_TIMEOUT_SECONDS = 5.0


def _number(name: str, default: float, minimum: float) -> float:
    raw = os.getenv(name) or str(default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not minimum <= value < float("inf"):
        raise ValueError(f"{name} must be at least {minimum:g}, got {raw!r}")
    return value


def model_timeout() -> float:
    """Seconds one model call may take, its retries included."""
    return _number("MARGIN_MODEL_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, 1)


def model_max_retries() -> int:
    """Further tries after a timeout, 429 or 5xx. The SDK waits longer each time, with jitter."""
    return int(_number("MARGIN_MODEL_MAX_RETRIES", DEFAULT_MAX_RETRIES, 0))


@cache
def get_client(endpoint: ModelEndpoint) -> AsyncOpenAI:
    """Reuse a client for each resolved endpoint, including credential changes."""
    return AsyncOpenAI(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        timeout=openai.Timeout(model_timeout(), connect=CONNECT_TIMEOUT_SECONDS),
        max_retries=model_max_retries(),
    )


@cache
def get_breaker(endpoint: ModelEndpoint) -> CircuitBreaker:
    return CircuitBreaker()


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
    # transport errors surface unwrapped when a stream breaks while being read.
    except _CONNECTION_ERRORS as exc:
        raise ModelUnavailable(f"{role} is unavailable") from exc


async def call_model(
    role: str,
    endpoint: ModelEndpoint,
    call: Callable[[], Awaitable[T]],
    *,
    streaming: bool = False,
) -> T:
    """Run one call within the time limit, and not at all while its model is known to be down.

    A streaming reply has only begun when this returns; read it with read_stream.
    """
    breaker = get_breaker(endpoint)
    if not breaker.allows_call():
        raise ModelUnavailable(f"{role} is unavailable (it failed repeatedly; retrying soon)")
    try:
        with model_errors(role):
            async with asyncio.timeout(model_timeout()):
                result = await call()
    except ModelUnavailable:
        breaker.record_failure()
        raise
    if not streaming:
        breaker.record_success()
    return result


async def read_stream(
    role: str, endpoint: ModelEndpoint, stream: AsyncStream[T]
) -> AsyncGenerator[T, None]:
    """Pass the pieces on; the first one, not the response headers, shows that the model works."""
    breaker = get_breaker(endpoint)
    try:
        with model_errors(role):
            # Leaving the block closes the model request, also when the reader goes away.
            async with stream as pieces:
                async for piece in pieces:
                    breaker.record_success()
                    yield piece
    except ModelUnavailable:
        breaker.record_failure()
        raise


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
        batch = [prefix + text for text in texts[start : start + 100]]
        response = await call_model(
            "Embedding model",
            resolved,
            partial(
                client.embeddings.create,
                model=resolved.model,
                input=batch,
                dimensions=_requested_size(resolved.model),
            ),
        )
        embeddings.extend(item.embedding for item in response.data)
    return embeddings
