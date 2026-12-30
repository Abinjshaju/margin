"""Shared row-level and advisory lock helpers and lock-order contract.

Lock order across the engine:
1. Job row (jobs.claim / jobs.require_claim)
2. Document row (FOR UPDATE or FOR SHARE via this module)
3. Collection registry (lock_collections_shared / lock_collections_exclusive)

Version-file advisory lock (namespace 'version-file'):
- Acquired in accept_upload before FileStore.keep and held until transaction commit/rollback.
- Tried in sweep (_sweep_orphan_library_files) with pg_try_advisory_xact_lock before unlinking
  a file whose version row is not yet visible.
"""

from __future__ import annotations

import hashlib
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

Conn = asyncpg.Connection | PoolConnectionProxy


def version_file_lock_key(library_id: UUID, version_id: UUID) -> int:
    """Return a 64-bit signed advisory lock key in the 'version-file' namespace."""
    digest = hashlib.blake2b(
        f"version-file:{library_id}:{version_id}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big", signed=True)


async def lock_document_for_update(conn: Conn, document_id: UUID) -> asyncpg.Record | None:
    """Lock a document row FOR UPDATE and return id, published_version_id, and deleted_at."""
    return await conn.fetchrow(
        "SELECT id, published_version_id, deleted_at FROM documents WHERE id = $1 FOR UPDATE",
        document_id,
    )


async def lock_document_for_share(conn: Conn, document_id: UUID) -> bool:
    """Lock a document row FOR SHARE; return True if present and not deleted."""
    row = await conn.fetchrow(
        "SELECT deleted_at FROM documents WHERE id = $1 FOR SHARE",
        document_id,
    )
    return row is not None and row["deleted_at"] is None
