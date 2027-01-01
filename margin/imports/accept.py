"""Orchestrate upload validation, room checks, idempotency, deduplication, and storage."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import AsyncIterable
from dataclasses import dataclass, replace
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.access import groups_for_upload
from margin.engine import Engine
from margin.errors import Conflict, Overloaded, StorageFull
from margin.imports.validation import request_digest, validate_upload_fields
from margin.reading.formats import HEAD_BYTES, MediaType, detect_format
from margin.scope import LibraryScope
from margin.storage import idempotency, usage, versions
from margin.storage.files import StagedFile
from margin.storage.locks import version_file_lock_key

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
GIB = 1024 * 1024 * 1024

Conn = asyncpg.Connection | PoolConnectionProxy


@dataclass(frozen=True)
class Upload:
    chunks: AsyncIterable[bytes]
    filename: str
    source_id: str | None = None
    source_url: str | None = None
    metadata: dict[str, str] | None = None
    idempotency_key: str | None = None
    access: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Accepted:
    document_id: UUID
    version_id: UUID
    job_id: UUID
    created: bool


def _lock_key(purpose: str, library_id: UUID, value: str) -> int:
    digest = hashlib.blake2b(f"{purpose}:{library_id}:{value}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


async def _check_room(conn: Conn, engine: Engine, incoming_bytes: int) -> None:
    # The queue limit is approximate across concurrent uploads; a slight overshoot is acceptable.
    queued = await conn.fetchval(
        "SELECT count(*) FROM jobs WHERE state = 'queued' AND kind = 'import'"
    )
    if int(queued or 0) >= engine.settings.max_queued_imports:
        raise Overloaded("Import queue is full; retry later")

    used = await engine.usage.current_used(conn)
    max_disk = engine.settings.max_disk_gb * GIB
    min_free = engine.settings.min_free_disk_gb * GIB
    free = usage.free_bytes(engine.files.root)
    if used + incoming_bytes > max_disk or free - incoming_bytes < min_free:
        raise StorageFull("Storage capacity limit reached")


async def _save_idempotency(
    conn: Conn,
    scope: LibraryScope,
    upload: Upload,
    digest: bytes,
    accepted: Accepted,
) -> None:
    await idempotency.save(
        conn,
        scope.library_id,
        upload.idempotency_key,
        digest,
        accepted.document_id,
        accepted.job_id,
    )


async def _reuse_or_replace(
    conn: Conn,
    engine: Engine,
    scope: LibraryScope,
    upload: Upload,
    existing: versions.ExistingVersion,
    clean_name: str,
    media_type: MediaType,
    staged: StagedFile,
    digest: bytes,
) -> Accepted:
    if upload.access is not None and set(upload.access) != set(existing.access):
        # Search copies carry the groups, so changing them means importing the document again.
        raise Conflict("To change a document's access groups, delete it and upload it again")
    if existing.state != "failed" and existing.sha256 == staged.sha256:
        await versions.update_optional_fields(
            conn, existing.document_id, source_url=upload.source_url, metadata=upload.metadata
        )
        job_id = await versions.newest_import_job(conn, existing.version_id)
        accepted = Accepted(existing.document_id, existing.version_id, job_id, created=False)
        await _save_idempotency(conn, scope, upload, digest, accepted)
        return accepted

    await _check_room(conn, engine, staged.size)
    next_number = existing.newest_number + 1
    await versions.bump_newest_number(conn, existing.document_id, next_number)
    await versions.update_optional_fields(
        conn, existing.document_id, source_url=upload.source_url, metadata=upload.metadata
    )
    version_id, job_id = await versions.create_version_and_job(
        conn,
        scope,
        document_id=existing.document_id,
        number=next_number,
        filename=clean_name,
        media_type=media_type,
        sha256=staged.sha256,
        size_bytes=staged.size,
    )
    accepted = Accepted(existing.document_id, version_id, job_id, created=True)
    await _save_idempotency(conn, scope, upload, digest, accepted)
    return accepted


async def _replay_idempotency(
    conn: Conn, scope: LibraryScope, upload: Upload, digest: bytes
) -> Accepted | None:
    if upload.idempotency_key is None:
        return None
    await conn.execute(
        "SELECT pg_advisory_xact_lock($1)",
        _lock_key("idem", scope.library_id, upload.idempotency_key),
    )
    hit = await idempotency.lookup(conn, scope.library_id, upload.idempotency_key, digest)
    if hit is None:
        return None
    return Accepted(hit.document_id, hit.version_id, hit.job_id, created=False)


async def _find_existing_version(
    conn: Conn, scope: LibraryScope, upload: Upload, staged: StagedFile
) -> versions.ExistingVersion | None:
    purpose = "source" if upload.source_id is not None else "content"
    value = upload.source_id if upload.source_id is not None else staged.sha256.hex()
    await conn.execute(
        "SELECT pg_advisory_xact_lock($1)", _lock_key(purpose, scope.library_id, value)
    )
    if upload.source_id is not None:
        existing = await versions.find_named_for_update(conn, scope.library_id, upload.source_id)
        if existing is not None and not set(existing.access).intersection(scope.access):
            raise Conflict("Document already exists with this source_id")
        return existing
    return await versions.find_unnamed_by_sha256_for_update(
        conn, scope.library_id, staged.sha256, groups_for_upload(upload.access, scope.access)
    )


async def _decide_in_tx(
    conn: Conn,
    engine: Engine,
    scope: LibraryScope,
    upload: Upload,
    clean_name: str,
    media_type: MediaType,
    staged: StagedFile,
    digest: bytes,
) -> Accepted:
    replay = await _replay_idempotency(conn, scope, upload, digest)
    if replay is not None:
        return replay

    existing = await _find_existing_version(conn, scope, upload, staged)
    if existing is not None:
        return await _reuse_or_replace(
            conn, engine, scope, upload, existing, clean_name, media_type, staged, digest
        )

    await _check_room(conn, engine, staged.size)
    doc_id = await versions.create_document(
        conn,
        replace(scope, access=groups_for_upload(upload.access, scope.access)),
        source_id=upload.source_id,
        source_url=upload.source_url,
        metadata=upload.metadata,
    )
    version_id, job_id = await versions.create_version_and_job(
        conn,
        scope,
        document_id=doc_id,
        number=1,
        filename=clean_name,
        media_type=media_type,
        sha256=staged.sha256,
        size_bytes=staged.size,
    )
    accepted = Accepted(doc_id, version_id, job_id, created=True)
    await _save_idempotency(conn, scope, upload, digest, accepted)
    return accepted


async def accept_upload(engine: Engine, scope: LibraryScope, upload: Upload) -> Accepted:
    if upload.access is not None:
        upload = replace(upload, access=groups_for_upload(upload.access, scope.access))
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
            access=upload.access or scope.access,
        )

        if upload.idempotency_key is not None:
            hit = await idempotency.lookup(
                engine.pool, scope.library_id, upload.idempotency_key, digest
            )
            if hit is not None:
                return Accepted(hit.document_id, hit.version_id, hit.job_id, created=False)

        async with engine.pool.acquire() as conn:
            tr = conn.transaction()
            await tr.start()
            keep_attempted = False
            accepted: Accepted | None = None
            try:
                accepted = await _decide_in_tx(
                    conn, engine, scope, upload, clean_name, media_type, staged, digest
                )
                if accepted.created:
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock($1)",
                        version_file_lock_key(scope.library_id, accepted.version_id),
                    )
                    keep_attempted = True
                    await engine.files.keep(staged, scope.library_id, accepted.version_id)
            except BaseException:
                with contextlib.suppress(Exception):
                    await tr.rollback()
                if keep_attempted and accepted is not None:
                    # A folder that refused the file may refuse this too; keep the first error.
                    with contextlib.suppress(OSError):
                        await engine.files.delete(scope.library_id, accepted.version_id)
                raise

            try:
                await tr.commit()
            except (asyncpg.IntegrityConstraintViolationError, asyncpg.SerializationError):
                if keep_attempted and accepted is not None:
                    await engine.files.delete(scope.library_id, accepted.version_id)
                raise

            if accepted.created:
                engine.usage.record_upload(staged.size)
            return accepted
    finally:
        engine.files.discard(staged)
