"""Shared runtime dependencies for ingestion, worker, and API handlers."""

from __future__ import annotations

from dataclasses import dataclass

import asyncpg

from margin.settings import Settings
from margin.storage.files import FileStore


@dataclass(frozen=True)
class Engine:
    pool: asyncpg.Pool
    files: FileStore
    settings: Settings
