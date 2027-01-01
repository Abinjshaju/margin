"""Document and version locking, creation, and lookup helpers for upload acceptance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import UUID, uuid4

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.reading.formats import MediaType
from margin.scope import LibraryScope

Conn = asyncpg.Connection | PoolConnectionProxy


@dataclass(frozen=True)
class ExistingVersion:
    document_id: UUID
    version_id: UUID
    newest_number: int
    sha256: bytes
    state: str
    access: tuple[str, ...]


async def find_named_for_update(
    conn: Conn, library_id: UUID, source_id: str
) -> ExistingVersion | None:
    row = await conn.fetchrow(
        """
        SELECT
            d.id AS document_id,
            d.newest_number,
            d.access,
            v.id AS version_id,
            v.sha256,
            v.state
        FROM documents d
        JOIN versions v
            ON v.document_id = d.id AND v.number = d.newest_number
        WHERE d.library_id = $1
          AND d.source_id = $2
          AND d.deleted_at IS NULL
        FOR UPDATE OF d
        """,
        library_id,
        source_id,
    )
    if row is None:
        return None
    return ExistingVersion(
        document_id=row["document_id"],
        version_id=row["version_id"],
        newest_number=int(row["newest_number"]),
        sha256=bytes(row["sha256"]),
        state=str(row["state"]),
        access=tuple(row["access"]),
    )


async def find_unnamed_by_sha256_for_update(
    conn: Conn, library_id: UUID, sha256: bytes, access: tuple[str, ...]
) -> ExistingVersion | None:
    """Find the same content for exactly the same groups; for others it is a new document."""
    row = await conn.fetchrow(
        """
        SELECT
            d.id AS document_id,
            d.newest_number,
            d.access,
            v.id AS version_id,
            v.sha256,
            v.state
        FROM documents d
        JOIN versions v
            ON v.document_id = d.id AND v.number = d.newest_number
        WHERE d.library_id = $1
          AND d.deleted_at IS NULL
          AND d.source_id IS NULL
          AND d.access @> $3::text[] AND d.access <@ $3::text[]
          AND v.sha256 = $2
        ORDER BY (v.state <> 'failed') DESC, d.created_at DESC, d.id DESC
        LIMIT 1
        FOR UPDATE OF d
        """,
        library_id,
        sha256,
        list(access),
    )
    if row is None:
        return None
    return ExistingVersion(
        document_id=row["document_id"],
        version_id=row["version_id"],
        newest_number=int(row["newest_number"]),
        sha256=bytes(row["sha256"]),
        state=str(row["state"]),
        access=tuple(row["access"]),
    )


async def update_optional_fields(
    conn: Conn,
    document_id: UUID,
    *,
    source_url: str | None,
    metadata: dict[str, str] | None,
) -> None:
    if source_url is not None:
        await conn.execute(
            "UPDATE documents SET source_url = $2 WHERE id = $1",
            document_id,
            source_url,
        )
    if metadata is not None:
        await conn.execute(
            "UPDATE documents SET metadata = $2::jsonb WHERE id = $1",
            document_id,
            json.dumps(metadata),
        )


async def newest_import_job(conn: Conn, version_id: UUID) -> UUID:
    job_id = await conn.fetchval(
        """
        SELECT id
        FROM jobs
        WHERE version_id = $1 AND kind = 'import'
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        version_id,
    )
    assert job_id is not None
    return UUID(str(job_id))


async def create_document(
    conn: Conn,
    scope: LibraryScope,
    *,
    source_id: str | None,
    source_url: str | None,
    metadata: dict[str, str] | None,
) -> UUID:
    document_id = uuid4()
    await conn.execute(
        """
        INSERT INTO documents (
            id, library_id, source_id, source_url, metadata, access, newest_number
        )
        VALUES ($1, $2, $3, $4, $5::jsonb, $6, 1)
        """,
        document_id,
        scope.library_id,
        source_id,
        source_url,
        json.dumps(metadata or {}),
        list(scope.access),
    )
    return document_id


async def bump_newest_number(conn: Conn, document_id: UUID, number: int) -> None:
    await conn.execute(
        "UPDATE documents SET newest_number = $2 WHERE id = $1",
        document_id,
        number,
    )


async def create_version_and_job(
    conn: Conn,
    scope: LibraryScope,
    *,
    document_id: UUID,
    number: int,
    filename: str,
    media_type: MediaType,
    sha256: bytes,
    size_bytes: int,
) -> tuple[UUID, UUID]:
    version_id = uuid4()
    job_id = uuid4()
    await conn.execute(
        """
        INSERT INTO versions (
            id, document_id, number, filename, media_type, sha256, size_bytes, state
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, 'importing')
        """,
        version_id,
        document_id,
        number,
        filename,
        media_type,
        sha256,
        size_bytes,
    )
    await conn.execute(
        """
        INSERT INTO jobs (id, library_id, kind, document_id, version_id, state)
        VALUES ($1, $2, 'import', $3, $4, 'queued')
        """,
        job_id,
        scope.library_id,
        document_id,
        version_id,
    )
    return version_id, job_id
