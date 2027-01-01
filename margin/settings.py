"""Application non-model settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _whole_number(name: str, default: int) -> int:
    """Like _positive_int, but 0 is allowed and switches the feature off."""
    return 0 if os.getenv(name, "").strip() == "0" else _positive_int(name, default)


def _similarity(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number from 0.9 to 1, got {raw!r}") from exc
    if not 0.9 <= value <= 1:
        raise ValueError(f"{name} must be a number from 0.9 to 1, got {raw!r}")
    return value


def _cors_origins() -> tuple[str, ...]:
    configured = os.getenv("MARGIN_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
    return tuple(origin.strip() for origin in configured.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    database_url: str
    qdrant_url: str
    data_dir: Path
    cors_origins: tuple[str, ...]
    host: str
    port: int
    max_queued_imports: int
    max_disk_gb: int
    min_free_disk_gb: int
    max_concurrent_answers: int = 4
    max_concurrent_searches: int = 8
    cache_ttl_seconds: int = 0
    cache_max_entries: int = 1000
    similar_cache_threshold: float | None = None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=os.getenv("MARGIN_DATABASE_URL", "").strip(),
            qdrant_url=os.getenv("MARGIN_QDRANT_URL", "http://127.0.0.1:6333").strip(),
            data_dir=Path(os.getenv("MARGIN_DATA_DIR", "data").strip() or "data"),
            cors_origins=_cors_origins(),
            host=os.getenv("MARGIN_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_positive_int("MARGIN_PORT", 8000),
            max_queued_imports=_positive_int("MARGIN_MAX_QUEUED_IMPORTS", 1000),
            max_disk_gb=_positive_int("MARGIN_MAX_DISK_GB", 40),
            min_free_disk_gb=_positive_int("MARGIN_MIN_FREE_DISK_GB", 2),
            max_concurrent_answers=_positive_int("MARGIN_MAX_CONCURRENT_ANSWERS", 4),
            max_concurrent_searches=_positive_int("MARGIN_MAX_CONCURRENT_SEARCHES", 8),
            cache_ttl_seconds=_whole_number("MARGIN_CACHE_TTL_SECONDS", 86_400),
            cache_max_entries=_positive_int("MARGIN_CACHE_MAX_ENTRIES", 1000),
            similar_cache_threshold=_similarity("MARGIN_SIMILAR_CACHE_THRESHOLD"),
        )
