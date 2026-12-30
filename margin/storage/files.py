"""Local file storage with staged uploads, size caps, and fsynced promotion."""

from __future__ import annotations

import hashlib
import os
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from margin.errors import NotFound, TooLarge


@dataclass(frozen=True)
class StagedFile:
    path: Path
    sha256: bytes
    size: int


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class FileStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _version_path(self, library_id: UUID, version_id: UUID) -> Path:
        return self.root / "libraries" / str(library_id) / str(version_id)

    async def stage(self, chunks: AsyncIterable[bytes], max_bytes: int) -> StagedFile:
        staging_dir = self.root / "staging"
        created_root = not self.root.exists()
        if created_root:
            self.root.mkdir(parents=True, exist_ok=True)
            _fsync_dir(self.root.parent)
        created_staging = not staging_dir.exists()
        if created_staging:
            staging_dir.mkdir(exist_ok=True)
            _fsync_dir(self.root)
        temp_path = staging_dir / f"{uuid4()}.part"

        hasher = hashlib.sha256()
        size = 0
        try:
            with temp_path.open("wb") as handle:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > max_bytes:
                        raise TooLarge(f"Upload exceeds maximum size of {max_bytes} bytes")
                    hasher.update(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

        return StagedFile(path=temp_path, sha256=hasher.digest(), size=size)

    def keep(self, staged: StagedFile, library_id: UUID, version_id: UUID) -> Path:
        target = self._version_path(library_id, version_id)
        if not self.root.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            _fsync_dir(self.root.parent)
        current = self.root
        for part in target.parent.relative_to(self.root).parts:
            next_dir = current / part
            if not next_dir.exists():
                next_dir.mkdir(exist_ok=True)
                _fsync_dir(current)
            current = next_dir

        os.replace(staged.path, target)
        with target.open("rb") as handle:
            os.fsync(handle.fileno())
        _fsync_dir(target.parent)
        _fsync_dir(staged.path.parent)
        return target

    def open(self, library_id: UUID, version_id: UUID) -> Path:
        target = self._version_path(library_id, version_id)
        if not target.is_file():
            raise NotFound("Stored file not found")
        return target

    def delete(self, library_id: UUID, version_id: UUID) -> None:
        self._version_path(library_id, version_id).unlink(missing_ok=True)

    def discard(self, staged: StagedFile) -> None:
        staged.path.unlink(missing_ok=True)
