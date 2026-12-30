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

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=os.getenv("MARGIN_DATABASE_URL", "").strip(),
            qdrant_url=os.getenv("MARGIN_QDRANT_URL", "http://localhost:6333").strip(),
            data_dir=Path(os.getenv("MARGIN_DATA_DIR", "data").strip() or "data"),
            cors_origins=_cors_origins(),
            host=os.getenv("MARGIN_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_positive_int("MARGIN_PORT", 8000),
        )
