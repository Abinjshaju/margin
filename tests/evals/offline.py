"""Run evaluations without the databases."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType

import pytest

from evals.search.library import library_name
from evals.search.store import EmbedDocuments, MemoryStore


def use_memory_library(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[str]:
    """Replace the module's benchmark library; the returned list collects the opened names."""
    opened: list[str] = []

    @asynccontextmanager
    async def open_library(
        identity: dict[str, object], data_dir: Path, embed: EmbedDocuments
    ) -> AsyncIterator[MemoryStore]:
        del data_dir
        opened.append(library_name(identity))
        yield MemoryStore(embed)

    monkeypatch.setattr(module, "open_library", open_library)
    return opened
