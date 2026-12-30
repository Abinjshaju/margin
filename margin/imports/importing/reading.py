"""Reading phase: sandboxed extraction, chunking, and atomic passage persistence."""

from __future__ import annotations

import asyncio

from margin.engine import Engine
from margin.errors import NotFound
from margin.imports.importing.common import (
    CrashHook,
    PermanentImportError,
    StorageIOError,
    VersionInfo,
    hit_hook,
    locked_doc_tx,
    set_progress,
)
from margin.reading.pdf import PdfLimits, UnreadableDocument
from margin.reading.sandbox import read_document
from margin.services.chunking import chunk_text
from margin.services.records import Page
from margin.services.search.config import RetrievalConfig
from margin.storage.jobs import ClaimedJob


async def ensure_passages(
    engine: Engine,
    job: ClaimedJob,
    info: VersionInfo,
    *,
    read_timeout: float,
    stop: asyncio.Event | None,
    crash_hook: CrashHook | None,
) -> int:
    existing = await engine.pool.fetchval(
        "SELECT count(*) FROM passages WHERE version_id = $1", info.version_id
    )
    if existing and int(existing) > 0:
        return int(existing)

    async with locked_doc_tx(engine, job, info.document_id) as conn:
        await set_progress(conn, job, phase="reading", done=0, total=0)

    try:
        path = engine.files.open(info.library_id, info.version_id)
    except NotFound as exc:
        raise PermanentImportError("missing_file", "The uploaded file is missing.") from exc
    except OSError as exc:
        raise StorageIOError(str(exc)) from exc

    try:
        pages = await read_document(
            path, info.media_type, PdfLimits(), timeout_seconds=read_timeout, stop=stop
        )
    except UnreadableDocument as exc:
        raise PermanentImportError("unreadable_file", exc.reason) from exc
    except OSError as exc:
        raise StorageIOError(str(exc)) from exc

    chunking = RetrievalConfig.app_default().chunking
    chunks: list[Page] = []
    for page in pages:
        chunks.extend(chunk_text(page["text"], page["page"], chunking))
    if not chunks:
        raise PermanentImportError("no_text", "No readable text was found in the file.")

    hit_hook(crash_hook, "after_read")

    rows = [
        (info.version_id, pos, int(chunk["page"]), chunk["text"])
        for pos, chunk in enumerate(chunks)
    ]
    async with locked_doc_tx(engine, job, info.document_id) as conn:
        await conn.executemany(
            "INSERT INTO passages (version_id, position, page, text) VALUES ($1, $2, $3, $4)",
            rows,
        )
        await conn.execute(
            "UPDATE versions SET page_count = $2, passage_count = $3 WHERE id = $1",
            info.version_id,
            len(pages),
            len(chunks),
        )
        await set_progress(conn, job, phase="reading", done=len(chunks), total=len(chunks))

    hit_hook(crash_hook, "after_passages")
    return len(chunks)
