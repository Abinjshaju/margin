"""Local file storage with staged uploads, size caps, and fsynced promotion."""

from __future__ import annotations

import asyncio
import contextlib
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

    def _prepare_staging(self) -> Path:
        staging_dir = self.root / "staging"
        if not self.root.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            _fsync_dir(self.root.parent)
        if not staging_dir.exists():
            staging_dir.mkdir(exist_ok=True)
            _fsync_dir(self.root)
        return staging_dir / f"{uuid4()}.part"

    async def stage(self, chunks: AsyncIterable[bytes], max_bytes: int) -> StagedFile:
        temp_path = await asyncio.to_thread(self._prepare_staging)
        hasher = hashlib.sha256()
        size = 0
        try:
            handle = await asyncio.to_thread(temp_path.open, "wb")
            try:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > max_bytes:
                        raise TooLarge(f"Upload exceeds maximum size of {max_bytes} bytes")
                    hasher.update(chunk)
                    await asyncio.to_thread(handle.write, chunk)
                await asyncio.to_thread(handle.flush)
                await asyncio.to_thread(os.fsync, handle.fileno())
            finally:
                await asyncio.to_thread(handle.close)
        except BaseException:
            await asyncio.to_thread(temp_path.unlink, missing_ok=True)
            raise

        return StagedFile(path=temp_path, sha256=hasher.digest(), size=size)

    def _keep_sync(self, staged: StagedFile, library_id: UUID, version_id: UUID) -> Path:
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

    async def keep(self, staged: StagedFile, library_id: UUID, version_id: UUID) -> Path:
        task = asyncio.create_task(
            asyncio.to_thread(self._keep_sync, staged, library_id, version_id)
        )
        try:
            return await asyncio.shield(task)
        except BaseException:
            while not task.done():
                with contextlib.suppress(BaseException):
                    await asyncio.shield(task)
            raise

    def open(self, library_id: UUID, version_id: UUID) -> Path:
        target = self._version_path(library_id, version_id)
        if not target.is_file():
            raise NotFound("Stored file not found")
        return target

    async def delete(self, library_id: UUID, version_id: UUID) -> None:
        await asyncio.to_thread(self._version_path(library_id, version_id).unlink, missing_ok=True)

    def discard(self, staged: StagedFile) -> None:
        staged.path.unlink(missing_ok=True)
