"""Indexing phase: write missing passage points to Qdrant in bounded batches."""

from __future__ import annotations

import asyncio

from margin.engine import Engine
from margin.imports.importing.common import (
    CrashHook,
    hit_hook,
    locked_doc_tx,
    passages_with_vectors,
    set_progress,
)
from margin.services.search.qdrant_index import IndexWriter, VersionTarget
from margin.storage.jobs import ClaimedJob

INDEX_BATCH_SIZE = 128


async def ensure_indexed(
    engine: Engine,
    writer: IndexWriter,
    job: ClaimedJob,
    target: VersionTarget,
    total_passages: int,
    *,
    stop: asyncio.Event | None,
    crash_hook: CrashHook | None,
) -> bool:
    async with locked_doc_tx(engine, job, target.document_id) as conn:
        missing = await writer.missing(conn, target)
        await set_progress(
            conn, job, phase="indexing", done=total_passages - len(missing), total=total_passages
        )

    done = total_passages - len(missing)
    for start in range(0, len(missing), INDEX_BATCH_SIZE):
        if stop is not None and stop.is_set():
            return False
        batch_pos = missing[start : start + INDEX_BATCH_SIZE]
        async with engine.pool.acquire() as conn:
            positions, texts, vecs = await passages_with_vectors(conn, target.version_id, batch_pos)

        done += len(positions)
        async with locked_doc_tx(engine, job, target.document_id) as conn:
            await writer.write(conn, target, texts, vecs, positions=positions)
            await set_progress(conn, job, phase="indexing", done=done, total=total_passages)
        hit_hook(crash_hook, "after_index_batch")

    hit_hook(crash_hook, "after_all_index")
    return True
