"""Scoped document reads, paginated listing, and batch existence checks."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import asyncpg

from margin.errors import InvalidRequest, NotFound
from margin.scope import LibraryScope
from margin.storage.job_views import JobRecord, job_columns, job_from_row

VALID_STATUSES = frozenset({"importing", "ready", "failed"})

# One statement serves a whole page: the newest version and its newest job come along.
_DOCUMENT_SELECT = f"""
    SELECT
        d.id, d.library_id, d.source_id, d.source_url, d.metadata, d.access,
        d.newest_number, d.published_version_id, v.state AS status, d.created_at,
        COALESCE(d.published_version_id, v.id) AS version_id,
        v.filename, v.media_type, v.page_count, v.passage_count,
        j.*
    FROM documents d
    LEFT JOIN versions v
        ON v.document_id = d.id AND v.number = d.newest_number
    LEFT JOIN LATERAL (
        SELECT {job_columns("jobs", "job_")}
        FROM jobs
        WHERE jobs.version_id = v.id
        ORDER BY jobs.created_at DESC, jobs.id DESC
        LIMIT 1
    ) j ON TRUE
"""
DOCUMENT_VISIBLE = "d.library_id = $1 AND d.deleted_at IS NULL AND d.access && $2::text[]"


@dataclass(frozen=True)
class DocumentRecord:
    id: UUID
    library_id: UUID
    source_id: str | None
    source_url: str | None
    metadata: dict[str, Any]
    access: tuple[str, ...]
    newest_number: int
    published_version_id: UUID | None
    status: str | None
    created_at: datetime
    version_id: UUID | None
    filename: str | None
    media_type: str | None
    pages: int | None
    passages: int
    latest_job: JobRecord | None


@dataclass(frozen=True)
class DocumentPage:
    items: list[DocumentRecord]
    next_cursor: str | None


def _encode_cursor(created_at: datetime, doc_id: UUID) -> str:
    payload = json.dumps({"t": created_at.isoformat(), "id": str(doc_id)}, separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or set(data) != {"t", "id"}:
            raise ValueError("unexpected cursor keys")
        raw_ts, raw_id = data["t"], data["id"]
        if not isinstance(raw_ts, str) or not isinstance(raw_id, str):
            raise ValueError("cursor fields must be strings")
        ts = datetime.fromisoformat(raw_ts)
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("cursor timestamp must include timezone")
        ts.astimezone(UTC)
        return ts, UUID(raw_id)
    except (ValueError, TypeError, OverflowError, binascii.Error, UnicodeDecodeError) as exc:
        raise InvalidRequest("Invalid pagination cursor") from exc


def _row_to_record(row: asyncpg.Record) -> DocumentRecord:
    raw_meta = row["metadata"]
    metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta)
    return DocumentRecord(
        id=row["id"],
        library_id=row["library_id"],
        source_id=row["source_id"],
        source_url=row["source_url"],
        metadata=metadata,
        access=tuple(row["access"]),
        newest_number=int(row["newest_number"]),
        published_version_id=row["published_version_id"],
        status=row["status"],
        created_at=row["created_at"],
        version_id=row["version_id"],
        filename=row["filename"],
        media_type=row["media_type"],
        pages=row["page_count"],
        passages=int(row["passage_count"] or 0),
        latest_job=job_from_row(row, "job_") if row["job_id"] is not None else None,
    )


async def get(pool: asyncpg.Pool, scope: LibraryScope, document_id: UUID) -> DocumentRecord | None:
    row = await pool.fetchrow(
        f"{_DOCUMENT_SELECT} WHERE {DOCUMENT_VISIBLE} AND d.id = $3",
        scope.library_id,
        list(scope.access),
        document_id,
    )
    return _row_to_record(row) if row is not None else None


async def list_page(
    pool: asyncpg.Pool,
    scope: LibraryScope,
    *,
    status: str | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> DocumentPage:
    if limit < 1 or limit > 100:
        raise InvalidRequest("limit must be between 1 and 100")
    if status is not None and status not in VALID_STATUSES:
        raise InvalidRequest(f"Unsupported status filter: {status!r}")

    cursor_ts, cursor_id = decode_cursor(cursor) if cursor is not None else (None, None)
    rows = await pool.fetch(
        f"""
        {_DOCUMENT_SELECT}
        WHERE {DOCUMENT_VISIBLE}
          AND ($3::text IS NULL OR v.state = $3::text)
          AND (
              $4::timestamptz IS NULL
              OR (d.created_at, d.id) < ($4::timestamptz, $5::uuid)
          )
        ORDER BY d.created_at DESC, d.id DESC
        LIMIT $6
        """,
        scope.library_id,
        list(scope.access),
        status,
        cursor_ts,
        cursor_id,
        limit + 1,
    )

    has_more = len(rows) > limit
    items = [_row_to_record(row) for row in rows[:limit]]
    next_cursor = _encode_cursor(items[-1].created_at, items[-1].id) if has_more and items else None
    return DocumentPage(items=items, next_cursor=next_cursor)


async def require_all(pool: asyncpg.Pool, scope: LibraryScope, ids: Sequence[UUID]) -> None:
    unique_ids = list(dict.fromkeys(ids))
    if not unique_ids:
        return
    rows = await pool.fetch(
        f"""
        SELECT d.id
        FROM documents d
        WHERE {DOCUMENT_VISIBLE}
          AND d.published_version_id IS NOT NULL
          AND d.id = ANY($3::uuid[])
        """,
        scope.library_id,
        list(scope.access),
        unique_ids,
    )
    if len(rows) != len(unique_ids):
        raise NotFound("One or more documents were not found")


@dataclass(frozen=True)
class DocumentFilter:
    """Which documents to look through: every condition given must hold."""

    metadata: dict[str, str] | None = None
    updated_after: datetime | None = None
    updated_before: datetime | None = None


async def matching_ids(
    pool: asyncpg.Pool,
    scope: LibraryScope,
    wanted: DocumentFilter,
    document_ids: Sequence[UUID] | None,
    limit: int,
) -> list[UUID]:
    """IDs of searchable documents that pass the filter; 'updated' is when the version came in."""
    rows = await pool.fetch(
        f"""
        SELECT d.id
        FROM documents d
        JOIN versions v ON v.id = d.published_version_id
        WHERE {DOCUMENT_VISIBLE}
          AND ($3::jsonb IS NULL OR d.metadata @> $3::jsonb)
          AND ($4::timestamptz IS NULL OR v.created_at >= $4::timestamptz)
          AND ($5::timestamptz IS NULL OR v.created_at < $5::timestamptz)
          AND ($6::uuid[] IS NULL OR d.id = ANY($6::uuid[]))
        ORDER BY d.id
        LIMIT $7
        """,
        scope.library_id,
        list(scope.access),
        json.dumps(wanted.metadata) if wanted.metadata else None,
        wanted.updated_after,
        wanted.updated_before,
        list(document_ids) if document_ids is not None else None,
        limit,
    )
    return [row["id"] for row in rows]


async def has_published(
    pool: asyncpg.Pool, scope: LibraryScope, document_ids: Sequence[UUID] | None = None
) -> bool:
    row = await pool.fetchval(
        f"""
        SELECT 1
        FROM documents d
        WHERE {DOCUMENT_VISIBLE}
          AND d.published_version_id IS NOT NULL
          AND ($3::uuid[] IS NULL OR d.id = ANY($3::uuid[]))
        LIMIT 1
        """,
        scope.library_id,
        list(scope.access),
        list(document_ids) if document_ids is not None else None,
    )
    return row is not None
