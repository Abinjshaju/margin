"""Shared runtime dependencies for ingestion, worker, and API handlers."""

from __future__ import annotations

from dataclasses import dataclass, field

import asyncpg
from qdrant_client import AsyncQdrantClient

from margin.services.search.collections import ALIAS_NAME
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage.files import FileStore
from margin.storage.usage import UsageMeter


@dataclass(frozen=True)
class Engine:
    pool: asyncpg.Pool
    files: FileStore
    settings: Settings
    qdrant: AsyncQdrantClient | None = None
    writer: IndexWriter | None = None
    alias_name: str = ALIAS_NAME
    usage: UsageMeter = field(default_factory=UsageMeter)
