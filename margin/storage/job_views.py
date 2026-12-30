"""What a library may read about its jobs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import asyncpg

from margin.scope import LibraryScope

_FIELDS = (
    "id",
    "kind",
    "document_id",
    "version_id",
    "state",
    "phase",
    "done",
    "total",
    "reason_code",
    "reason",
    "created_at",
    "finished_at",
)


@dataclass(frozen=True)
class JobRecord:
    id: UUID
    kind: str
    document_id: UUID | None
    version_id: UUID | None
    state: str
    phase: str | None
    done: int
    total: int
    reason_code: str | None
    reason: str | None
    next_attempt_at: datetime | None
    created_at: datetime
    finished_at: datetime | None


def job_columns(table: str, prefix: str = "") -> str:
    """The select list `job_from_row` reads, optionally renamed to sit beside other columns."""
    plain = ", ".join(f"{table}.{field} AS {prefix}{field}" for field in _FIELDS)
    waiting = (
        f"CASE WHEN {table}.state = 'queued' AND {table}.run_after > clock_timestamp() "
        f"THEN {table}.run_after END AS {prefix}next_attempt_at"
    )
    return f"{plain}, {waiting}"


def job_from_row(row: asyncpg.Record, prefix: str = "") -> JobRecord:
    return JobRecord(**{field: row[f"{prefix}{field}"] for field in (*_FIELDS, "next_attempt_at")})


async def get(pool: asyncpg.Pool, scope: LibraryScope, job_id: UUID) -> JobRecord | None:
    """A job outlives its document, so only a surviving document can restrict access."""
    row = await pool.fetchrow(
        f"""
        SELECT {job_columns("j")}
        FROM jobs j
        WHERE j.id = $1
          AND j.library_id = $2
          AND NOT EXISTS (
              SELECT 1 FROM documents d
              WHERE d.id = j.document_id AND NOT (d.access && $3::text[])
          )
        """,
        job_id,
        scope.library_id,
        list(scope.access),
    )
    return job_from_row(row) if row is not None else None
