"""Session-isolated Postgres and Qdrant fixtures for integration tests."""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient, models

from margin.engine import Engine
from margin.services.search import collections
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage.database import migrate, open_database
from margin.storage.files import FileStore


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    if os.getenv("MARGIN_REQUIRE_INTEGRATION") == "1":
        pytest.fail(f"{name} is required when MARGIN_REQUIRE_INTEGRATION=1")
    pytest.skip(f"Integration tests skipped: {name} is not set")


def _with_db_name(url: str, db_name: str) -> str:
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    admin_url = _require_env("MARGIN_TEST_DATABASE_URL")
    session_db = f"margin_test_{uuid4().hex[:12]}"

    async def _create() -> None:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(f'CREATE DATABASE "{session_db}"')
        finally:
            await conn.close()

    async def _drop() -> None:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = $1 AND pid <> pg_backend_pid()",
                session_db,
            )
            await conn.execute(f'DROP DATABASE IF EXISTS "{session_db}"')
        finally:
            await conn.close()

    asyncio.run(_create())
    session_url = _with_db_name(admin_url, session_db)
    try:
        yield session_url
    finally:
        asyncio.run(_drop())


@pytest.fixture(scope="session")
def test_qdrant_prefix() -> Iterator[str]:
    qdrant_url = _require_env("MARGIN_TEST_QDRANT_URL")
    prefix = f"test_{uuid4().hex[:10]}_"
    try:
        yield prefix
    finally:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url)
        try:
            for collection in client.get_collections().collections:
                if collection.name.startswith(prefix):
                    client.delete_collection(collection.name)
        finally:
            client.close()


@pytest_asyncio.fixture
async def qdrant_env(
    db_pool: asyncpg.Pool, test_qdrant_prefix: str
) -> AsyncIterator[tuple[AsyncQdrantClient, str, str]]:
    url = os.environ["MARGIN_TEST_QDRANT_URL"]
    alias_name = f"{test_qdrant_prefix}passages"
    client = AsyncQdrantClient(url=url)
    try:
        col_name = await collections.ensure_collection(
            db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
        )
        yield client, alias_name, col_name
    finally:
        with contextlib.suppress(Exception):
            await client.update_collection_aliases(
                change_aliases_operations=[
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias_name)
                    )
                ]
            )
        with contextlib.suppress(Exception):
            for col in (await client.get_collections()).collections:
                if col.name.startswith(test_qdrant_prefix):
                    await client.delete_collection(col.name)
        await client.close()


@pytest.fixture
def qdrant_url(test_qdrant_prefix: str) -> str:
    del test_qdrant_prefix  # it skips the test without Qdrant and cleans up afterwards
    return os.environ["MARGIN_TEST_QDRANT_URL"]


def make_engine(
    pool: asyncpg.Pool, client: AsyncQdrantClient, alias_name: str, data_dir: Path
) -> Engine:
    return Engine(
        pool=pool,
        files=FileStore(data_dir),
        settings=Settings.from_env(),
        qdrant=client,
        writer=IndexWriter(client, alias_name),
        alias_name=alias_name,
    )


@pytest_asyncio.fixture
async def db_pool(test_database_url: str) -> AsyncIterator[asyncpg.Pool]:
    pool = await open_database(test_database_url)
    try:
        await migrate(pool)
        async with pool.acquire() as conn:
            tables = await conn.fetch(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name <> 'schema_migrations'"
            )
            names = [f'"{row["table_name"]}"' for row in tables]
            if names:
                await conn.execute(f"TRUNCATE TABLE {', '.join(names)} RESTART IDENTITY CASCADE")
        yield pool
    finally:
        await pool.close()
