"""Durable float32 embeddings, committed one successful provider batch at a time."""

import hashlib
import json
import sqlite3
import struct
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Literal, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError

from evals.budget import check_budget
from margin.services.providers import (
    ModelEndpoint,
    embed_texts,
)
from margin.services.providers import (
    ModelUnavailable as ProviderModelUnavailable,
)

T = TypeVar("T")
Kind = Literal["document", "query"]


class ModelUnavailable(RuntimeError):
    pass


async def model_call(operation: Callable[[], Awaitable[T]]) -> T:
    try:
        # The shared OpenAI client retries transient failures twice with growing waits:
        # three HTTP attempts total. An outer retry would multiply those attempts.
        return await operation()
    except (APIConnectionError, APITimeoutError, APIStatusError, ProviderModelUnavailable):
        raise ModelUnavailable("Model service unavailable; this run can be resumed") from None


def cache_key(model: str, kind: Kind, text: str) -> str:
    payload = json.dumps([model, kind, text], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *args: object) -> None:
        self.connection.close()

    def _read(self, key: str) -> list[float] | None:
        row = self.connection.execute(
            "SELECT vector FROM embeddings WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        raw: bytes = row[0]
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))

    def document_embedder(
        self, endpoint: ModelEndpoint, max_cost: float
    ) -> Callable[[list[str]], Awaitable[list[list[float]]]]:
        return lambda texts: self.embed(texts, "document", endpoint, max_cost)

    async def embed(
        self,
        texts: list[str],
        kind: Kind,
        endpoint: ModelEndpoint,
        max_cost: float,
        *,
        batch_size: int = 100,
    ) -> list[list[float]]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        keys = [cache_key(endpoint.model, kind, text) for text in texts]
        vectors = {key: self._read(key) for key in keys}
        missing = list(
            dict(
                (key, text) for key, text in zip(keys, texts, strict=True) if vectors[key] is None
            ).items()
        )
        for start in range(0, len(missing), min(batch_size, 100)):
            batch = missing[start : start + min(batch_size, 100)]
            check_budget(endpoint, max_cost)
            embedded = await model_call(
                partial(embed_texts, [text for _, text in batch], kind=kind, endpoint=endpoint)
            )
            if len(embedded) != len(batch):
                raise ValueError("Embedding provider returned the wrong number of vectors")
            for (key, _), vector in zip(batch, embedded, strict=True):
                raw = struct.pack(f"<{len(vector)}f", *vector)
                self.connection.execute(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?)", (key, raw)
                )
                vectors[key] = list(struct.unpack(f"<{len(vector)}f", raw))
            self.connection.commit()
        return [cached for key in keys if (cached := vectors[key]) is not None]
