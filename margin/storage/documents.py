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

VALID_STATUSES = frozenset({"importing", "ready", "failed"})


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
        ts = datetime.fromisoformat(data["t"])
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("cursor timestamp must include timezone")
        ts.astimezone(UTC)
        return ts, UUID(data["id"])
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
    )


async def get(pool: asyncpg.Pool, scope: LibraryScope, document_id: UUID) -> DocumentRecord | None:
    row = await pool.fetchrow(
        """
        SELECT
            d.id, d.library_id, d.source_id, d.source_url, d.metadata, d.access,
            d.newest_number, d.published_version_id, v.state AS status, d.created_at
        FROM documents d
        LEFT JOIN versions v
            ON v.document_id = d.id AND v.number = d.newest_number
        WHERE d.id = $1
          AND d.library_id = $2
          AND d.deleted_at IS NULL
          AND d.access && $3::text[]
        """,
        document_id,
        scope.library_id,
        list(scope.access),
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

    cursor_ts: datetime | None = None
    cursor_id: UUID | None = None
    if cursor is not None:
        cursor_ts, cursor_id = decode_cursor(cursor)

    rows = await pool.fetch(
        """
        SELECT
            d.id, d.library_id, d.source_id, d.source_url, d.metadata, d.access,
            d.newest_number, d.published_version_id, v.state AS status, d.created_at
        FROM documents d
        LEFT JOIN versions v
            ON v.document_id = d.id AND v.number = d.newest_number
        WHERE d.library_id = $1
          AND d.deleted_at IS NULL
          AND d.access && $2::text[]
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
        """
        SELECT id
        FROM documents
        WHERE library_id = $1
          AND deleted_at IS NULL
          AND access && $2::text[]
          AND published_version_id IS NOT NULL
          AND id = ANY($3::uuid[])
        """,
        scope.library_id,
        list(scope.access),
        unique_ids,
    )
    if len(rows) != len(unique_ids):
        raise NotFound("One or more documents were not found")
