"""Bulk folder import directly through accept_upload without HTTP."""

from __future__ import annotations

import asyncio
import contextlib
import os
import unicodedata
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from margin.engine import Engine
from margin.errors import (
    InvalidRequest,
    NotFound,
    Overloaded,
    StorageFull,
    TooLarge,
    UnsupportedType,
)
from margin.imports.accept import MAX_UPLOAD_BYTES, Upload, accept_upload
from margin.imports.validation import MAX_SOURCE_ID_CHARS
from margin.reading.formats import HEAD_BYTES, clean_filename, detect_format
from margin.scope import LibraryScope
from margin.storage import libraries
from margin.storage.database import is_db_outage

CHUNK_BYTES = 65_536
INITIAL_WAIT_SECONDS = 2.0
MAX_WAIT_SECONDS = 30.0
MAX_EXAMPLES = 100
WAIT_POLL_SECONDS = 1.0

ReportFn = Callable[[str], None]


def _noop_report(_message: str) -> None:
    pass


class BulkFileError(Exception):
    """Wraps local file-read OSError so it is never treated as a database outage."""


@dataclass(frozen=True)
class BulkResult:
    imported: int
    unchanged: int
    failed: int
    skipped: int
    failed_examples: tuple[str, ...] = ()
    skipped_examples: tuple[str, ...] = ()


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


def _check_file_header(path: Path, resolved: Path) -> str | None:
    try:
        clean_filename(path.name)
        with resolved.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
        detect_format(path.name, head)
    except (InvalidRequest, UnsupportedType) as exc:
        return exc.message
    except OSError as exc:
        return f"cannot read file ({exc})"
    return None


def _check_entry(root: Path, path: Path, rel_posix: str) -> tuple[Path, str] | str:
    """Validate symlink, size, path length, and header; return (resolved, source_id) or reason."""
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return "unreadable or broken symlink"

    if not resolved.is_relative_to(root):
        return "symlink leads outside folder"
    if resolved.is_dir():
        return "symlink to folder"
    if not resolved.is_file():
        return "not a regular file"

    source_id = unicodedata.normalize("NFC", rel_posix)
    if len(source_id) > MAX_SOURCE_ID_CHARS:
        return f"path exceeds {MAX_SOURCE_ID_CHARS} characters"

    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return f"cannot stat file ({exc})"
    if size == 0:
        return "empty file"
    if size > MAX_UPLOAD_BYTES:
        return "exceeds 25 MB limit"

    header_err = _check_file_header(path, resolved)
    if header_err is not None:
        return header_err
    return resolved, source_id


async def _sleep_wait(seconds: float, stop: asyncio.Event | None) -> None:
    if stop is not None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=seconds)
    else:
        await asyncio.sleep(seconds)


async def _accept_with_wait(
    engine: Engine,
    scope: LibraryScope,
    resolved: Path,
    filename: str,
    source_id: str,
    report: ReportFn,
    stop: asyncio.Event | None,
) -> tuple[UUID, bool] | None:
    delay = INITIAL_WAIT_SECONDS
    while True:
        if stop is not None and stop.is_set():
            return None
        try:
            accepted = await accept_upload(
                engine,
                scope,
                Upload(chunks=_file_chunks(resolved), filename=filename, source_id=source_id),
            )
            return accepted.job_id, accepted.created
        except StorageFull:
            raise
        except Overloaded:
            report(f"Queue full while importing {source_id}; waiting {delay:.0f}s")
        except Exception as exc:
            if not is_db_outage(exc):
                raise
            report(f"Database unavailable while importing {source_id}; waiting {delay:.0f}s")
        await _sleep_wait(delay, stop)
        delay = min(MAX_WAIT_SECONDS, delay * 2.0)


async def _wait_for_jobs(
    engine: Engine,
    job_sources: list[tuple[UUID, str]],
    report: ReportFn,
    stop: asyncio.Event | None,
) -> tuple[int, list[str]]:
    """Wait until all jobs from this run reach ready or failed; return (failed_count, examples)."""
    pending = dict(job_sources)
    failed_count = 0
    failed_examples: list[str] = []

    while pending and (stop is None or not stop.is_set()):
        ids = list(pending.keys())
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            rows = await engine.pool.fetch(
                "SELECT id, state, reason FROM jobs WHERE id = ANY($1::uuid[])", batch
            )
            found_ids = set()
            for row in rows:
                jid: UUID = row["id"]
                found_ids.add(jid)
                state = str(row["state"])
                if state == "ready":
                    pending.pop(jid, None)
                elif state == "failed":
                    src = pending.pop(jid, str(jid))
                    failed_count += 1
                    reason = row["reason"] or "import failed"
                    msg = f"{src}: {reason}"
                    report(f"Failed: {msg}")
                    if len(failed_examples) < MAX_EXAMPLES:
                        failed_examples.append(msg)
            for jid in batch:
                if jid not in found_ids:
                    pending.pop(jid, None)
        if pending:
            await _sleep_wait(WAIT_POLL_SECONDS, stop)

    return failed_count, failed_examples


def _iter_sorted_files(root: Path) -> Iterator[tuple[Path, str, bool]]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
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


class _BulkCounts:
    def __init__(self) -> None:
        self.imported = 0
        self.unchanged = 0
        self.failed = 0
        self.skipped = 0
        self.failed_examples: list[str] = []
        self.skipped_examples: list[str] = []
        self.wait_jobs: list[tuple[UUID, str]] = []

    def add_skip(self, rel_or_source: str, reason: str) -> None:
        self.skipped += 1
        if len(self.skipped_examples) < MAX_EXAMPLES:
            self.skipped_examples.append(f"{rel_or_source}: {reason}")

    def add_fail(self, message: str, report: ReportFn) -> None:
        self.failed += 1
        report(f"Failed: {message}")
        if len(self.failed_examples) < MAX_EXAMPLES:
            self.failed_examples.append(message)


async def _process_entry(
    engine: Engine,
    scope: LibraryScope,
    root: Path,
    entry: Path,
    rel_posix: str,
    *,
    wait: bool,
    report: ReportFn,
    stop: asyncio.Event | None,
    counts: _BulkCounts,
) -> bool:
    checked = _check_entry(root, entry, rel_posix)
    if isinstance(checked, str):
        counts.add_skip(rel_posix, checked)
        return True

    resolved, source_id = checked
    try:
        outcome = await _accept_with_wait(
            engine, scope, resolved, entry.name, source_id, report, stop
        )
    except StorageFull:
        raise
    except (InvalidRequest, UnsupportedType, TooLarge) as exc:
        counts.add_skip(source_id, exc.message)
        return True
    except Exception as exc:
        counts.add_fail(f"{source_id}: {exc}", report)
        return True

    if outcome is None:
        return False
    job_id, created = outcome
    if created:
        counts.imported += 1
        if wait:
            counts.wait_jobs.append((job_id, source_id))
    else:
        counts.unchanged += 1
    return True


async def import_folder(
    engine: Engine,
    library: str,
    folder: Path,
    report: ReportFn = _noop_report,
    *,
    wait: bool = False,
    stop: asyncio.Event | None = None,
) -> BulkResult:
    """Import all supported files from `folder` into `library` in sorted order."""
    library_id = await libraries.find(engine.pool, library)
    if library_id is None:
        raise NotFound(f"Library {library!r} not found")
    root = folder.resolve()
    if not root.is_dir():
        raise InvalidRequest(f"Folder {str(folder)!r} does not exist")

    scope = LibraryScope(library_id=library_id)
    counts = _BulkCounts()

    for entry, rel_posix, is_hidden in _iter_sorted_files(root):
        if stop is not None and stop.is_set():
            break
        if is_hidden:
            counts.add_skip(rel_posix, "hidden file")
            continue
        if not await _process_entry(
            engine,
            scope,
            root,
            entry,
            rel_posix,
            wait=wait,
            report=report,
            stop=stop,
            counts=counts,
        ):
            break

    if wait and counts.wait_jobs and (stop is None or not stop.is_set()):
        job_failed, job_examples = await _wait_for_jobs(engine, counts.wait_jobs, report, stop)
        counts.failed += job_failed
        for ex in job_examples:
            if len(counts.failed_examples) < MAX_EXAMPLES:
                counts.failed_examples.append(ex)

    report(
        f"Done: {counts.imported} imported, {counts.unchanged} unchanged, "
        f"{counts.failed} failed, {counts.skipped} skipped"
    )
    return BulkResult(
        imported=counts.imported,
        unchanged=counts.unchanged,
        failed=counts.failed,
        skipped=counts.skipped,
        failed_examples=tuple(counts.failed_examples),
        skipped_examples=tuple(counts.skipped_examples),
    )
