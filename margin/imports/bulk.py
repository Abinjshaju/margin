"""Bulk folder import directly through accept_upload without HTTP."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import unicodedata
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from uuid import UUID

import asyncpg

from margin.engine import Engine
from margin.errors import (
    InvalidRequest,
    NotFound,
    Overloaded,
    StorageFailed,
    StorageFull,
    TooLarge,
    UnsupportedType,
)
from margin.imports.accept import MAX_UPLOAD_BYTES, Upload, accept_upload
from margin.imports.validation import MAX_SOURCE_ID_CHARS
from margin.reading.formats import HEAD_BYTES, clean_filename, detect_format
from margin.reporting import ReportFn, noop_report
from margin.scope import LibraryScope
from margin.storage import libraries
from margin.storage.database import is_db_outage

CHUNK_BYTES = 65_536
INITIAL_WAIT_SECONDS = 2.0
MAX_WAIT_SECONDS = 30.0
MAX_EXAMPLES = 100
WAIT_POLL_SECONDS = 1.0
# How many jobs --wait asks about in one query.
WAIT_WINDOW = 500

_T = TypeVar("_T")


class BulkFileError(Exception):
    """Wraps local file-read OSError so it is never treated as a database outage."""


class _Stopped(Exception):
    """The user asked to stop while the command was waiting."""


@dataclass(frozen=True)
class BulkResult:
    imported: int
    unchanged: int
    failed: int
    skipped: int
    failed_examples: tuple[str, ...] = ()
    skipped_examples: tuple[str, ...] = ()
    interrupted: bool = False


@dataclass(frozen=True)
class Rejected:
    """Why a file is not imported; `failed` if it should have been but couldn't be read."""

    reason: str
    failed: bool = False


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    try:
        with path.open("rb") as handle:
            while True:
                chunk = await asyncio.to_thread(handle.read, CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
    except OSError as exc:
        raise BulkFileError(str(exc)) from exc


def _check_file_header(path: Path, resolved: Path) -> Rejected | None:
    try:
        clean_filename(path.name)
        with resolved.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
        detect_format(path.name, head)
    except (InvalidRequest, UnsupportedType) as exc:
        return Rejected(exc.message)
    except OSError as exc:
        return Rejected(f"cannot read file ({exc})", failed=True)
    return None


def _resolve_inside(root: Path, path: Path) -> Path | Rejected:
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            return Rejected("symlink leads outside folder")
        if resolved.is_dir():
            return Rejected("symlink to folder")
        if not resolved.is_file():
            return Rejected("not a regular file")
    except FileNotFoundError:
        return Rejected("broken symlink")
    except RuntimeError:  # a symlink loop, before Python 3.13
        return Rejected("symlink loop")
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return Rejected("symlink loop")
        return Rejected(f"cannot read file ({exc})", failed=True)
    return resolved


def _check_entry(root: Path, path: Path, rel_posix: str) -> tuple[Path, str] | Rejected:
    """Validate symlink, size, path length, and header; return (resolved, source_id) or why not."""
    resolved = _resolve_inside(root, path)
    if isinstance(resolved, Rejected):
        return resolved

    source_id = unicodedata.normalize("NFC", rel_posix)
    if len(source_id) > MAX_SOURCE_ID_CHARS:
        return Rejected(f"path exceeds {MAX_SOURCE_ID_CHARS} characters")

    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return Rejected(f"cannot stat file ({exc})", failed=True)
    if size == 0:
        return Rejected("empty file")
    if size > MAX_UPLOAD_BYTES:
        return Rejected("exceeds 25 MB limit")

    return _check_file_header(path, resolved) or (resolved, source_id)


async def _sleep_wait(seconds: float, stop: asyncio.Event | None) -> None:
    if stop is not None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=seconds)
    else:
        await asyncio.sleep(seconds)


def _stopping(stop: asyncio.Event | None) -> bool:
    return stop is not None and stop.is_set()


async def _wait_out_outage(
    action: Callable[[], Awaitable[_T]],
    doing: str,
    report: ReportFn,
    stop: asyncio.Event | None,
) -> _T:
    """Repeat `action` through a full queue or a database outage; raise _Stopped on request."""
    delay = INITIAL_WAIT_SECONDS
    while not _stopping(stop):
        try:
            return await action()
        except Overloaded:
            report(f"Queue full while {doing}; waiting {delay:.0f}s")
        except Exception as exc:
            if not is_db_outage(exc):
                raise
            report(f"Database unavailable while {doing}; waiting {delay:.0f}s")
        await _sleep_wait(delay, stop)
        delay = min(MAX_WAIT_SECONDS, delay * 2.0)
    raise _Stopped


def _walk_entries(
    root: Path, on_error: Callable[[OSError], None]
) -> Iterator[tuple[Path, str, bool]]:
    """Yield (path, relative name, hidden) in sorted order; report folders that can't be read."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=on_error):
        current = Path(dirpath)
        hidden_dirs = sorted(d for d in dirnames if d.startswith("."))
        symlink_dirs = sorted(
            d for d in dirnames if not d.startswith(".") and (current / d).is_symlink()
        )
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and not (current / d).is_symlink()
        )
        for d in hidden_dirs:
            entry = current / d
            yield entry, entry.relative_to(root).as_posix(), True
        for d in symlink_dirs:
            entry = current / d
            yield entry, entry.relative_to(root).as_posix(), False
        for name in sorted(filenames):
            entry = current / name
            rel = entry.relative_to(root).as_posix()
            yield entry, rel, name.startswith(".")


class _BulkRun:
    """One folder import: its target, its counts and the jobs still to wait for."""

    def __init__(
        self,
        engine: Engine,
        scope: LibraryScope,
        root: Path,
        report: ReportFn,
        stop: asyncio.Event | None,
    ) -> None:
        self.engine = engine
        self.scope = scope
        self.root = root
        self.report = report
        self.stop = stop
        self.imported = 0
        self.unchanged = 0
        self.failed = 0
        self.skipped = 0
        self.failed_examples: list[str] = []
        self.skipped_examples: list[str] = []
        self.job_ids: list[UUID] = []
        self._source_ids: set[str] = set()

    def add_skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        if len(self.skipped_examples) < MAX_EXAMPLES:
            self.skipped_examples.append(f"{name}: {reason}")

    def add_fail(self, message: str) -> None:
        self.failed += 1
        self.report(f"Failed: {message}")
        if len(self.failed_examples) < MAX_EXAMPLES:
            self.failed_examples.append(message)

    def add_unreadable_folder(self, error: OSError) -> None:
        folder = Path(error.filename or self.root)
        name = folder.relative_to(self.root) if folder.is_relative_to(self.root) else folder
        self.add_fail(f"{name.as_posix()}: cannot read folder ({error.strerror})")

    async def _accept(self, resolved: Path, filename: str, source_id: str) -> tuple[UUID, bool]:
        async def upload() -> tuple[UUID, bool]:
            chunks = _file_chunks(resolved)
            accepted = await accept_upload(
                self.engine,
                self.scope,
                Upload(chunks=chunks, filename=filename, source_id=source_id),
            )
            return accepted.job_id, accepted.created

        return await _wait_out_outage(upload, f"importing {source_id}", self.report, self.stop)

    async def import_entry(self, entry: Path, rel_posix: str, *, wait: bool) -> None:
        checked = _check_entry(self.root, entry, rel_posix)
        if isinstance(checked, Rejected):
            if checked.failed:
                self.add_fail(f"{rel_posix}: {checked.reason}")
            else:
                self.add_skip(rel_posix, checked.reason)
            return

        resolved, source_id = checked
        if source_id in self._source_ids:
            self.add_skip(rel_posix, "same name as another file in a different Unicode form")
            return
        self._source_ids.add(source_id)

        try:
            job_id, created = await self._accept(resolved, entry.name, source_id)
        except (StorageFull, StorageFailed, _Stopped):
            raise
        except (InvalidRequest, UnsupportedType, TooLarge) as exc:
            self.add_skip(source_id, exc.message)
        except Exception as exc:
            self.add_fail(f"{source_id}: {exc}")
        else:
            if not created:
                self.unchanged += 1
                return
            self.imported += 1
            if wait:
                self.job_ids.append(job_id)

    async def _poll(self, window: set[UUID]) -> None:
        """Drop finished jobs from the window and count the failed ones."""
        rows = await self.engine.pool.fetch(
            "SELECT j.id, j.state, j.reason, d.source_id FROM jobs j "
            "LEFT JOIN documents d ON d.id = j.document_id WHERE j.id = ANY($1::uuid[])",
            list(window),
        )
        unfinished: set[UUID] = set()
        for row in rows:
            if row["state"] == "failed":
                name = row["source_id"] or str(row["id"])
                self.add_fail(f"{name}: {row['reason'] or 'import failed'}")
            elif row["state"] != "ready":
                unfinished.add(row["id"])
        window &= unfinished

    async def wait_for_jobs(self) -> None:
        """Wait until every job of this run is ready or failed."""
        queued = deque(self.job_ids)
        window: set[UUID] = set()
        while queued or window:
            while queued and len(window) < WAIT_WINDOW:
                window.add(queued.popleft())
            await _wait_out_outage(
                lambda: self._poll(window), "waiting for imports", self.report, self.stop
            )
            if window:
                await _sleep_wait(WAIT_POLL_SECONDS, self.stop)

    async def walk(self, *, wait: bool) -> None:
        for entry, rel_posix, is_hidden in _walk_entries(self.root, self.add_unreadable_folder):
            if _stopping(self.stop):
                return
            if is_hidden:
                self.add_skip(rel_posix, "hidden file")
                continue
            await self.import_entry(entry, rel_posix, wait=wait)

    def result(self) -> BulkResult:
        interrupted = _stopping(self.stop)
        self.report(
            f"{'Stopped before finishing' if interrupted else 'Done'}: "
            f"{self.imported} imported, {self.unchanged} unchanged, "
            f"{self.failed} failed, {self.skipped} skipped"
        )
        return BulkResult(
            imported=self.imported,
            unchanged=self.unchanged,
            failed=self.failed,
            skipped=self.skipped,
            failed_examples=tuple(self.failed_examples),
            skipped_examples=tuple(self.skipped_examples),
            interrupted=interrupted,
        )


async def _find_library(
    pool: asyncpg.Pool, library: str, report: ReportFn, stop: asyncio.Event | None
) -> UUID:
    library_id = await _wait_out_outage(
        lambda: libraries.find(pool, library), "looking up the library", report, stop
    )
    if library_id is None:
        raise NotFound(f"Library {library!r} not found")
    return library_id


async def import_folder(
    engine: Engine,
    library: str,
    folder: Path,
    report: ReportFn = noop_report,
    *,
    wait: bool = False,
    stop: asyncio.Event | None = None,
) -> BulkResult:
    """Import all supported files from `folder` into `library` in sorted order."""
    try:
        library_id = await _find_library(engine.pool, library, report, stop)
    except _Stopped:
        return BulkResult(imported=0, unchanged=0, failed=0, skipped=0, interrupted=True)
    root = folder.resolve()
    if not root.is_dir():
        raise InvalidRequest(f"Folder {str(folder)!r} does not exist")

    run = _BulkRun(engine, LibraryScope(library_id=library_id), root, report, stop)
    with contextlib.suppress(_Stopped):
        await run.walk(wait=wait)
        await run.wait_for_jobs()
    return run.result()
