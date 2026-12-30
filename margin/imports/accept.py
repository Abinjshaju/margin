"""Orchestrate upload validation, room checks, idempotency, deduplication, and storage."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.engine import Engine
from margin.errors import Overloaded, StorageFull
from margin.imports.validation import request_digest, validate_upload_fields
from margin.reading.formats import HEAD_BYTES, MediaType, detect_format
from margin.scope import LibraryScope
from margin.storage import idempotency, usage, versions
from margin.storage.files import StagedFile

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
GIB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class Upload:
    chunks: AsyncIterable[bytes]
    filename: str
    source_id: str | None = None
    source_url: str | None = None
    metadata: dict[str, str] | None = None
    idempotency_key: str | None = None


@dataclass(frozen=True)
class Accepted:
    document_id: UUID
    version_id: UUID
    job_id: UUID
    created: bool


def _lock_key(purpose: str, library_id: UUID, value: str) -> int:
    digest = hashlib.blake2b(f"{purpose}:{library_id}:{value}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


async def _check_room(engine: Engine, incoming_bytes: int) -> None:
    queued = await engine.pool.fetchval(
        "SELECT count(*) FROM jobs WHERE state = 'queued' AND kind = 'import'"
    )
    if int(queued or 0) >= engine.settings.max_queued_imports:
        raise Overloaded("Import queue is full; retry later")

    used = await usage.used_bytes(engine.pool)
    max_disk = engine.settings.max_disk_gb * GIB
    min_free = engine.settings.min_free_disk_gb * GIB
    free = usage.free_bytes(engine.files.root)
    if used + incoming_bytes > max_disk or free - incoming_bytes < min_free:
        raise StorageFull("Storage capacity limit reached")


async def _reuse_existing(
    conn: asyncpg.Connection | PoolConnectionProxy,
    scope: LibraryScope,
    upload: Upload,
    existing: versions.ExistingVersion,
    request_sha256: bytes,
) -> Accepted:
    await versions.update_optional_fields(
        conn, existing.document_id, source_url=upload.source_url, metadata=upload.metadata
    )
    job_id = await versions.newest_import_job(conn, existing.version_id)
    accepted = Accepted(existing.document_id, existing.version_id, job_id, created=False)
    await idempotency.save(
        conn,
        scope.library_id,
        upload.idempotency_key,
        request_sha256,
        accepted.document_id,
        accepted.job_id,
    )
    return accepted


async def _create_new_version(
    conn: asyncpg.Connection | PoolConnectionProxy,
    scope: LibraryScope,
    upload: Upload,
    *,
    document_id: UUID,
    number: int,
    clean_name: str,
    media_type: MediaType,
    staged: StagedFile,
    request_sha256: bytes,
) -> Accepted:
    version_id, job_id = await versions.create_version_and_job(
        conn,
        scope,
        document_id=document_id,
        number=number,
        filename=clean_name,
        media_type=media_type,
        sha256=staged.sha256,
        size_bytes=staged.size,
    )
    accepted = Accepted(document_id, version_id, job_id, created=True)
    await idempotency.save(
        conn,
        scope.library_id,
        upload.idempotency_key,
        request_sha256,
        accepted.document_id,
        accepted.job_id,
    )
    return accepted


async def _decide_in_tx(
    conn: asyncpg.Connection | PoolConnectionProxy,
    scope: LibraryScope,
    upload: Upload,
    clean_name: str,
    media_type: MediaType,
    staged: StagedFile,
    request_sha256: bytes,
) -> Accepted:
    if upload.idempotency_key is not None:
        await conn.execute(
            "SELECT pg_advisory_xact_lock($1)",
            _lock_key("idem", scope.library_id, upload.idempotency_key),
        )
        hit = await idempotency.lookup(
            conn, scope.library_id, upload.idempotency_key, request_sha256
        )
        if hit is not None:
            return Accepted(hit.document_id, hit.version_id, hit.job_id, created=False)

    purpose = "source" if upload.source_id is not None else "content"
    value = upload.source_id if upload.source_id is not None else staged.sha256.hex()
    await conn.execute(
        "SELECT pg_advisory_xact_lock($1)", _lock_key(purpose, scope.library_id, value)
    )

    if upload.source_id is not None:
        existing = await versions.find_named_for_update(conn, scope.library_id, upload.source_id)
        if existing is not None:
            if existing.state != "failed" and existing.sha256 == staged.sha256:
                return await _reuse_existing(conn, scope, upload, existing, request_sha256)
            next_number = existing.newest_number + 1
            await versions.bump_newest_number(conn, existing.document_id, next_number)
            await versions.update_optional_fields(
                conn, existing.document_id, source_url=upload.source_url, metadata=upload.metadata
            )
            return await _create_new_version(
                conn,
                scope,
                upload,
                document_id=existing.document_id,
                number=next_number,
                clean_name=clean_name,
                media_type=media_type,
                staged=staged,
                request_sha256=request_sha256,
            )
    else:
        existing = await versions.find_unnamed_by_sha256_for_update(
            conn, scope.library_id, staged.sha256
        )
        if existing is not None:
            return await _reuse_existing(conn, scope, upload, existing, request_sha256)

    doc_id = await versions.create_document(
        conn,
        scope,
        source_id=upload.source_id,
        source_url=upload.source_url,
        metadata=upload.metadata,
    )
    return await _create_new_version(
        conn,
        scope,
        upload,
        document_id=doc_id,
        number=1,
        clean_name=clean_name,
        media_type=media_type,
        staged=staged,
        request_sha256=request_sha256,
    )


async def accept_upload(engine: Engine, scope: LibraryScope, upload: Upload) -> Accepted:
    clean_name = validate_upload_fields(
        filename=upload.filename,
        source_id=upload.source_id,
        source_url=upload.source_url,
        metadata=upload.metadata,
        idempotency_key=upload.idempotency_key,
    )
    staged = await engine.files.stage(upload.chunks, MAX_UPLOAD_BYTES)
    try:
        with staged.path.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
        media_type = detect_format(clean_name, head)
        digest = request_digest(
            file_sha256=staged.sha256,
            filename=clean_name,
            source_id=upload.source_id,
            source_url=upload.source_url,
            metadata=upload.metadata,
        )

        if upload.idempotency_key is not None:
            hit = await idempotency.lookup(
                engine.pool, scope.library_id, upload.idempotency_key, digest
            )
            if hit is not None:
                return Accepted(hit.document_id, hit.version_id, hit.job_id, created=False)

        await _check_room(engine, staged.size)

        async with engine.pool.acquire() as conn:
            tr = conn.transaction()
            await tr.start()
            kept_path: Path | None = None
            try:
                accepted = await _decide_in_tx(
                    conn, scope, upload, clean_name, media_type, staged, digest
                )
                if accepted.created:
                    kept_path = engine.files.keep(staged, scope.library_id, accepted.version_id)
            except BaseException:
                with contextlib.suppress(Exception):
                    await tr.rollback()
                if kept_path is not None:
                    engine.files.delete(scope.library_id, accepted.version_id)
                raise

            try:
                await tr.commit()
            except asyncpg.PostgresConnectionError:
                raise
            except asyncpg.PostgresError:
                if kept_path is not None:
                    engine.files.delete(scope.library_id, accepted.version_id)
                raise

            return accepted
    finally:
        engine.files.discard(staged)
