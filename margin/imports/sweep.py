"""Periodic cleanup of superseded/failed versions, idempotency keys, and orphan files."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable
from pathlib import Path
from uuid import UUID

from margin.engine import Engine

logger = logging.getLogger(__name__)

SWEEP_BATCH_SIZE = 50
FILE_SWEEP_BATCH_SIZE = 500
STAGED_ORPHAN_SECONDS = 3600.0


async def _purge_superseded_indexes(engine: Engine) -> None:
    assert engine.writer is not None
    rows = await engine.pool.fetch(
        """
        SELECT v.id AS version_id, v.document_id
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.state IN ('superseded', 'failed')
          AND v.index_purged = FALSE
          AND d.published_version_id IS DISTINCT FROM v.id
        LIMIT $1
        """,
        SWEEP_BATCH_SIZE,
    )
    for row in rows:
        ver_id: UUID = row["version_id"]
        doc_id: UUID = row["document_id"]
        async with engine.pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT id FROM documents WHERE id = $1 FOR UPDATE", doc_id)
            await engine.writer.remove(conn, [ver_id])
            await conn.execute("DELETE FROM passages WHERE version_id = $1", ver_id)
            await conn.execute("DELETE FROM passage_vectors WHERE version_id = $1", ver_id)
            await conn.execute("UPDATE versions SET index_purged = TRUE WHERE id = $1", ver_id)


async def _delete_expired_superseded_versions(engine: Engine) -> None:
    assert engine.writer is not None
    rows = await engine.pool.fetch(
        """
        SELECT v.id AS version_id, v.document_id, d.library_id, v.index_purged
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.state = 'superseded'
          AND v.superseded_at IS NOT NULL
          AND v.superseded_at < clock_timestamp() - interval '24 hours'
          AND d.published_version_id IS DISTINCT FROM v.id
        LIMIT $1
        """,
        SWEEP_BATCH_SIZE,
    )
    for row in rows:
        ver_id: UUID = row["version_id"]
        doc_id: UUID = row["document_id"]
        lib_id: UUID = row["library_id"]
        if not row["index_purged"]:
            async with engine.pool.acquire() as conn, conn.transaction():
                await conn.execute("SELECT id FROM documents WHERE id = $1 FOR UPDATE", doc_id)
                await engine.writer.remove(conn, [ver_id])
        await engine.files.delete(lib_id, ver_id)
        async with engine.pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT id FROM documents WHERE id = $1 FOR UPDATE", doc_id)
            await conn.execute("DELETE FROM versions WHERE id = $1", ver_id)


async def _delete_expired_idempotency_keys(engine: Engine) -> None:
    await engine.pool.execute(
        "DELETE FROM idempotency_keys WHERE created_at < clock_timestamp() - interval '24 hours'"
    )


def _scan_old_staged_files(root: Path, cutoff: float) -> list[Path]:
    staging_dir = root / "staging"
    if not staging_dir.is_dir():
        return []
    old: list[Path] = []
    for entry in staging_dir.iterdir():
        if entry.is_file() and entry.stat().st_mtime < cutoff:
            old.append(entry)
    return old


async def _sweep_old_staged_files(root: Path, cutoff: float) -> None:
    old = await asyncio.to_thread(_scan_old_staged_files, root, cutoff)
    for start in range(0, len(old), FILE_SWEEP_BATCH_SIZE):
        for entry in old[start : start + FILE_SWEEP_BATCH_SIZE]:
            entry.unlink(missing_ok=True)
        await asyncio.sleep(0)


def _scan_old_library_files(root: Path, cutoff: float) -> list[tuple[Path, UUID]]:
    libs_dir = root / "libraries"
    if not libs_dir.is_dir():
        return []
    candidates: list[tuple[Path, UUID]] = []
    for lib_dir in libs_dir.iterdir():
        if not lib_dir.is_dir():
            continue
        for entry in lib_dir.iterdir():
            if not entry.is_file() or entry.stat().st_mtime >= cutoff:
                continue
            try:
                ver_id = UUID(entry.name)
            except ValueError:
                continue
            candidates.append((entry, ver_id))
    return candidates


async def _sweep_orphan_library_files(engine: Engine, cutoff: float) -> None:
    candidates = await asyncio.to_thread(_scan_old_library_files, engine.files.root, cutoff)
    for start in range(0, len(candidates), FILE_SWEEP_BATCH_SIZE):
        batch = candidates[start : start + FILE_SWEEP_BATCH_SIZE]
        rows = await engine.pool.fetch(
            "SELECT id FROM versions WHERE id = ANY($1::uuid[])",
            [ver_id for _, ver_id in batch],
        )
        known = {row["id"] for row in rows}
        for path, ver_id in batch:
            if ver_id not in known:
                path.unlink(missing_ok=True)
        await asyncio.sleep(0)


async def _run_step(name: str, coro: Awaitable[None]) -> None:
    try:
        await coro
    except Exception:
        logger.warning("Sweep step %s failed", name, exc_info=True)


async def sweep(engine: Engine, *, include_files: bool = True) -> None:
    """Run all cleanup steps independently so one failure never blocks the others."""
    cutoff = time.time() - STAGED_ORPHAN_SECONDS
    await _run_step("purge_superseded_indexes", _purge_superseded_indexes(engine))
    await _run_step(
        "delete_expired_superseded_versions", _delete_expired_superseded_versions(engine)
    )
    await _run_step("delete_expired_idempotency_keys", _delete_expired_idempotency_keys(engine))
    if include_files:
        await _run_step("sweep_orphan_library_files", _sweep_orphan_library_files(engine, cutoff))
        await _run_step(
            "sweep_old_staged_files", _sweep_old_staged_files(engine.files.root, cutoff)
        )
