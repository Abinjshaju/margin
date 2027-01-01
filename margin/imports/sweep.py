"""Periodic cleanup of superseded/failed versions, idempotency keys, and orphan files."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import Awaitable
from pathlib import Path
from uuid import UUID

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.storage import response_cache
from margin.storage.locks import lock_document_for_update, version_file_lock_key

logger = logging.getLogger(__name__)

SWEEP_BATCH_SIZE = 50
FILE_SWEEP_BATCH_SIZE = 500
STAGED_ORPHAN_SECONDS = 3600.0
FAILURE_BACKOFF_SECONDS = 300.0

_failed_versions_until: dict[UUID, float] = {}


def _skipped_version_ids(now: float) -> list[UUID]:
    expired = [vid for vid, until in _failed_versions_until.items() if until <= now]
    for vid in expired:
        _failed_versions_until.pop(vid, None)
    return list(_failed_versions_until.keys())


def _mark_version_failed(version_id: UUID, now: float) -> None:
    _failed_versions_until[version_id] = now + FAILURE_BACKOFF_SECONDS


async def _purge_superseded_indexes(engine: Engine) -> None:
    assert engine.writer is not None
    now = time.monotonic()
    rows = await engine.pool.fetch(
        """
        SELECT v.id AS version_id, v.document_id
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.state IN ('superseded', 'failed')
          AND v.index_purged = FALSE
          AND d.published_version_id IS DISTINCT FROM v.id
          AND NOT (v.id = ANY($2::uuid[]))
        ORDER BY v.superseded_at ASC NULLS LAST, v.id ASC
        LIMIT $1
        """,
        SWEEP_BATCH_SIZE,
        _skipped_version_ids(now),
    )
    for row in rows:
        ver_id: UUID = row["version_id"]
        doc_id: UUID = row["document_id"]
        try:
            async with engine.pool.acquire() as conn, conn.transaction():
                await lock_document_for_update(conn, doc_id)
                await engine.writer.remove(conn, [ver_id])
                await conn.execute("DELETE FROM passages WHERE version_id = $1", ver_id)
                await conn.execute("DELETE FROM passage_vectors WHERE version_id = $1", ver_id)
                await conn.execute("UPDATE versions SET index_purged = TRUE WHERE id = $1", ver_id)
        except ServiceUnavailable:
            logger.warning("Qdrant unavailable while purging version %s; stopping step", ver_id)
            break
        except Exception:
            _mark_version_failed(ver_id, time.monotonic())
            logger.warning("Failed to purge superseded version %s", ver_id, exc_info=True)


async def _delete_expired_superseded_versions(engine: Engine) -> None:
    assert engine.writer is not None
    now = time.monotonic()
    rows = await engine.pool.fetch(
        """
        SELECT v.id AS version_id, v.document_id, d.library_id, v.index_purged
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.state = 'superseded'
          AND v.superseded_at IS NOT NULL
          AND v.superseded_at < clock_timestamp() - interval '24 hours'
          AND d.published_version_id IS DISTINCT FROM v.id
          AND NOT (v.id = ANY($2::uuid[]))
        ORDER BY v.superseded_at ASC, v.id ASC
        LIMIT $1
        """,
        SWEEP_BATCH_SIZE,
        _skipped_version_ids(now),
    )
    for row in rows:
        ver_id: UUID = row["version_id"]
        doc_id: UUID = row["document_id"]
        lib_id: UUID = row["library_id"]
        try:
            if not row["index_purged"]:
                async with engine.pool.acquire() as conn, conn.transaction():
                    await lock_document_for_update(conn, doc_id)
                    await engine.writer.remove(conn, [ver_id])
            await engine.files.delete(lib_id, ver_id)
            async with engine.pool.acquire() as conn, conn.transaction():
                await lock_document_for_update(conn, doc_id)
                await conn.execute("DELETE FROM versions WHERE id = $1", ver_id)
        except ServiceUnavailable:
            logger.warning("Qdrant unavailable while deleting version %s; stopping step", ver_id)
            break
        except Exception:
            _mark_version_failed(ver_id, time.monotonic())
            logger.warning("Failed to delete expired version %s", ver_id, exc_info=True)


async def _delete_expired_idempotency_keys(engine: Engine) -> None:
    await engine.pool.execute(
        "DELETE FROM idempotency_keys WHERE created_at < clock_timestamp() - interval '24 hours'"
    )


def _scan_old_staged_files(root: Path, cutoff: float) -> list[Path]:
    old: list[Path] = []
    staging_dir = root / "staging"
    if staging_dir.is_dir():
        for entry in staging_dir.iterdir():
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    old.append(entry)
            except OSError:
                continue
    temp_dir = Path(tempfile.gettempdir())
    if temp_dir.is_dir():
        for entry in temp_dir.glob("margin-read-*.jsonl"):
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    old.append(entry)
            except OSError:
                continue
    return old


async def _sweep_old_staged_files(root: Path, cutoff: float) -> None:
    old = await asyncio.to_thread(_scan_old_staged_files, root, cutoff)
    for start in range(0, len(old), FILE_SWEEP_BATCH_SIZE):
        for entry in old[start : start + FILE_SWEEP_BATCH_SIZE]:
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                logger.warning("Failed to remove temporary file %s", entry, exc_info=True)
        await asyncio.sleep(0)


def _scan_old_library_files(root: Path, cutoff: float) -> list[tuple[Path, UUID, UUID]]:
    libs_dir = root / "libraries"
    if not libs_dir.is_dir():
        return []
    candidates: list[tuple[Path, UUID, UUID]] = []
    for lib_dir in libs_dir.iterdir():
        if not lib_dir.is_dir():
            continue
        try:
            lib_id = UUID(lib_dir.name)
        except ValueError:
            continue
        for entry in lib_dir.iterdir():
            try:
                if not entry.is_file() or entry.stat().st_mtime >= cutoff:
                    continue
                ver_id = UUID(entry.name)
            except (OSError, ValueError):
                continue
            candidates.append((entry, lib_id, ver_id))
    return candidates


async def _sweep_orphan_library_files(engine: Engine, cutoff: float) -> None:
    candidates = await asyncio.to_thread(_scan_old_library_files, engine.files.root, cutoff)
    for start in range(0, len(candidates), FILE_SWEEP_BATCH_SIZE):
        batch = candidates[start : start + FILE_SWEEP_BATCH_SIZE]
        rows = await engine.pool.fetch(
            "SELECT id FROM versions WHERE id = ANY($1::uuid[])",
            [ver_id for _, _, ver_id in batch],
        )
        known = {row["id"] for row in rows}
        for path, lib_id, ver_id in batch:
            if ver_id in known:
                continue
            try:
                async with engine.pool.acquire() as conn, conn.transaction():
                    locked = await conn.fetchval(
                        "SELECT pg_try_advisory_xact_lock($1)",
                        version_file_lock_key(lib_id, ver_id),
                    )
                    if not locked:
                        continue
                    exists = await conn.fetchval("SELECT 1 FROM versions WHERE id = $1", ver_id)
                    if exists is None:
                        path.unlink(missing_ok=True)
            except Exception:
                logger.warning("Failed to sweep orphan file %s", path, exc_info=True)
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
    await _run_step("delete_expired_responses", response_cache.delete_expired(engine.pool))
    if include_files:
        await _run_step("sweep_orphan_library_files", _sweep_orphan_library_files(engine, cutoff))
        await _run_step(
            "sweep_old_staged_files", _sweep_old_staged_files(engine.files.root, cutoff)
        )
