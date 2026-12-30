"""Embedding phase: batch-by-batch text loading, validation, and float32 persistence."""

from __future__ import annotations

import asyncio
import math
import struct

from margin.engine import Engine
from margin.imports.importing.common import (
    CrashHook,
    EmbedFn,
    PermanentImportError,
    VersionInfo,
    hit_hook,
    locked_doc_tx,
    set_progress,
)
from margin.services.search.collections import DEFAULT_VECTOR_SIZE
from margin.storage.jobs import ClaimedJob

EMBED_BATCH_SIZE = 32


def _pack_vector(vector: list[float]) -> bytes:
    if len(vector) != DEFAULT_VECTOR_SIZE:
        raise PermanentImportError(
            "invalid_vector",
            f"The embedding model returns {len(vector)} numbers per text; "
            f"Margin needs a model with {DEFAULT_VECTOR_SIZE}.",
        )
    if not all(math.isfinite(x) for x in vector):
        raise PermanentImportError("invalid_vector", "Embedding model returned an invalid vector.")
    return struct.pack(f"<{DEFAULT_VECTOR_SIZE}f", *vector)


async def ensure_vectors(
    engine: Engine,
    job: ClaimedJob,
    info: VersionInfo,
    total_passages: int,
    *,
    embed_fn: EmbedFn,
    stop: asyncio.Event | None,
    crash_hook: CrashHook | None,
) -> bool:
    saved_rows = await engine.pool.fetch(
        "SELECT position FROM passage_vectors WHERE version_id = $1", info.version_id
    )
    saved = {int(r["position"]) for r in saved_rows}
    remaining = [pos for pos in range(total_passages) if pos not in saved]

    async with locked_doc_tx(engine, job, info.document_id) as conn:
        await set_progress(conn, job, phase="embedding", done=len(saved), total=total_passages)

    done = len(saved)
    for start in range(0, len(remaining), EMBED_BATCH_SIZE):
        if stop is not None and stop.is_set():
            return False
        batch_pos = remaining[start : start + EMBED_BATCH_SIZE]
        batch = await engine.pool.fetch(
            "SELECT position, text FROM passages "
            "WHERE version_id = $1 AND position = ANY($2::int[]) ORDER BY position ASC",
            info.version_id,
            batch_pos,
        )
        vectors = await embed_fn([str(r["text"]) for r in batch], "document")
        if len(vectors) != len(batch):
            raise PermanentImportError(
                "invalid_vector", "Embedding model returned wrong number of vectors."
            )
        packed = [
            (info.version_id, int(row["position"]), _pack_vector(vec))
            for row, vec in zip(batch, vectors, strict=True)
        ]
        done += len(batch)
        async with locked_doc_tx(engine, job, info.document_id) as conn:
            await conn.executemany(
                "INSERT INTO passage_vectors (version_id, position, vector) "
                "VALUES ($1, $2, $3) ON CONFLICT (version_id, position) DO NOTHING",
                packed,
            )
            await set_progress(conn, job, phase="embedding", done=done, total=total_passages)
        hit_hook(crash_hook, "after_vector_batch")
    return True
