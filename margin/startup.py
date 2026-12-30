"""Open the Engine that both the API and the worker run on."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.services.providers import get_model_name
from margin.services.search.collections import ALIAS_NAME, ensure_collection
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage.database import migrate, open_database
from margin.storage.files import FileStore


class StartupError(ServiceUnavailable):
    """One plain line saying why the process cannot start; never carries an address."""

    def __init__(self, message: str, *, temporary: bool = False) -> None:
        super().__init__(message)
        self.temporary = temporary


async def _open_pool(url: str) -> asyncpg.Pool:
    if not url:
        raise StartupError("Margin cannot start: MARGIN_DATABASE_URL is required")
    try:
        return await open_database(url)
    except (OSError, TimeoutError, ValueError, asyncpg.PostgresError) as exc:
        raise StartupError(
            f"Margin cannot start: Postgres is not reachable ({type(exc).__name__})",
            temporary=True,
        ) from exc


async def _prepare(pool: asyncpg.Pool, client: AsyncQdrantClient, alias_name: str) -> None:
    try:
        await migrate(pool)
        await ensure_collection(
            pool, client, embedding_model=get_model_name("embedding"), alias_name=alias_name
        )
    except ServiceUnavailable as exc:
        raise StartupError("Margin cannot start: Qdrant is not reachable", temporary=True) from exc
    except (OSError, TimeoutError, asyncpg.InterfaceError) as exc:
        raise StartupError(
            f"Margin cannot start: the Postgres connection failed ({type(exc).__name__})",
            temporary=True,
        ) from exc
    except (RuntimeError, asyncpg.PostgresError) as exc:
        raise StartupError(f"Margin cannot start: {' '.join(str(exc).split())}") from exc


@asynccontextmanager
async def open_engine(settings: Settings, *, alias_name: str = ALIAS_NAME) -> AsyncIterator[Engine]:
    """Migrate, make sure the index exists, and close both connections afterwards."""
    pool = await _open_pool(settings.database_url)
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        await _prepare(pool, client, alias_name)
        yield Engine(
            pool=pool,
            files=FileStore(settings.data_dir),
            settings=settings,
            qdrant=client,
            writer=IndexWriter(client, alias_name),
            alias_name=alias_name,
        )
    finally:
        await client.close()
        await pool.close()
