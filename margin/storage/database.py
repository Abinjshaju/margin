"""Asyncpg connection pool and advisory-locked SQL migrations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
MIGRATION_LOCK_ID = 7_421_903

_DB_OUTAGE_EXCEPTIONS = (
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    asyncpg.AdminShutdownError,
    asyncpg.CannotConnectNowError,
    asyncpg.TooManyConnectionsError,
    OSError,
    TimeoutError,
)


def is_db_outage(exc: BaseException) -> bool:
    """Return True for transient database connection, capacity, or shutdown errors."""
    return isinstance(exc, _DB_OUTAGE_EXCEPTIONS)


async def open_database(url: str) -> asyncpg.Pool:
    """Open a bounded asyncpg pool (max 5 connections)."""
    if not url:
        raise ValueError("Database URL is required")
    return await asyncpg.create_pool(dsn=url, min_size=1, max_size=5)


def _migration_checksum(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


async def is_current(pool: asyncpg.Pool) -> bool:
    """Whether every migration this code ships has been applied unchanged."""
    rows = await pool.fetch("SELECT version, checksum FROM schema_migrations")
    applied = {row["version"]: row["checksum"] for row in rows}
    return all(
        applied.get(path.name) == _migration_checksum(path.read_text(encoding="utf-8"))
        for path in MIGRATIONS_DIR.glob("*.sql")
    )


async def migrate(pool: asyncpg.Pool) -> list[str]:
    """Apply pending SQL migrations once under a Postgres advisory lock."""
    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    applied: list[str] = []

    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_advisory_lock($1)", MIGRATION_LOCK_ID)
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    checksum TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            existing_rows = await conn.fetch("SELECT version, checksum FROM schema_migrations")
            existing = {row["version"]: row["checksum"] for row in existing_rows}

            for path in migration_files:
                version = path.name
                sql = path.read_text(encoding="utf-8")
                checksum = _migration_checksum(sql)

                if version in existing:
                    if existing[version] != checksum:
                        raise RuntimeError(
                            f"Migration {version} checksum mismatch: "
                            f"expected {existing[version]}, got {checksum}"
                        )
                    continue

                async with conn.transaction():
                    await conn.execute(sql)
                    await conn.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                        version,
                        checksum,
                    )
                applied.append(version)
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", MIGRATION_LOCK_ID)

    return applied
