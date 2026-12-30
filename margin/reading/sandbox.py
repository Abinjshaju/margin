"""Subprocess-isolated document reader with memory, timeout, and stop bounds."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import resource
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

from margin.reading.formats import MediaType
from margin.reading.pdf import PdfLimits, UnreadableDocument, read_pdf
from margin.reading.text import read_text
from margin.services.records import Page

logger = logging.getLogger(__name__)

SANDBOX_TIMEOUT_SECONDS = 300.0
SANDBOX_MEMORY_BYTES = 1024 * 1024 * 1024
_REPO_ROOT = Path(__file__).resolve().parents[2]


class SandboxStopped(Exception):
    """Raised when document reading is aborted because the worker is stopping."""


def _apply_memory_limit() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_MEMORY_BYTES, SANDBOX_MEMORY_BYTES))
    except (ValueError, OSError) as exc:
        logger.debug("Skipping RLIMIT_AS in sandbox child: %s", exc)


def _minimal_env() -> dict[str, str]:
    env = {"PYTHON_DOTENV_DISABLED": "1", "PYTHONPATH": str(_REPO_ROOT)}
    for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _start_child_watchdog(parent_pid: int, timeout_seconds: float) -> None:
    """Terminate the child if its parent exits or the deadline passes (macOS + Linux)."""
    if hasattr(signal, "alarm") and timeout_seconds > 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(max(1, math.ceil(timeout_seconds) + 1))

    deadline = time.monotonic() + timeout_seconds
    interval = min(0.2, max(0.05, timeout_seconds / 4.0))

    def _watch() -> None:
        while True:
            time.sleep(interval)
            if time.monotonic() >= deadline:
                os._exit(124)
            if os.getppid() != parent_pid:
                os._exit(125)
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                os._exit(125)
            except PermissionError:
                pass

    threading.Thread(target=_watch, daemon=True).start()


def _run_child(argv: list[str]) -> int:
    if len(argv) not in {5, 7}:
        return 1
    input_path = Path(argv[0])
    output_path = Path(argv[1])
    media_type = argv[2]
    limits = PdfLimits(max_pages=int(argv[3]), max_characters=int(argv[4]))
    if len(argv) == 7:
        _start_child_watchdog(parent_pid=int(argv[5]), timeout_seconds=float(argv[6]))

    _apply_memory_limit()
    try:
        contents = input_path.read_bytes()
        if media_type == "application/pdf":
            pages = read_pdf(contents, limits)
        elif media_type in {"text/plain", "text/markdown"}:
            pages = read_text(contents, limits)
        else:
            raise UnreadableDocument(f"Unsupported media type: {media_type}")
    except UnreadableDocument as exc:
        output_path.write_text(json.dumps({"error": exc.reason}) + "\n", encoding="utf-8")
        return 2

    with output_path.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps({"page": page["page"], "text": page["text"]}) + "\n")
    return 0


async def _kill_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


async def _wait_for_child(
    proc: asyncio.subprocess.Process,
    timeout_seconds: float,
    stop: asyncio.Event | None,
) -> None:
    wait_task = asyncio.create_task(proc.wait())
    stop_task = asyncio.create_task(stop.wait()) if stop is not None else None
    tasks: set[asyncio.Task[object]] = {wait_task}
    if stop_task is not None:
        tasks.add(stop_task)
    try:
        done, pending = await asyncio.wait(
            tasks, timeout=timeout_seconds, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if not done:
            await _kill_process(proc)
            raise UnreadableDocument("The file took too long to read.")
        if stop_task is not None and stop_task in done:
            await _kill_process(proc)
            raise SandboxStopped
    except asyncio.CancelledError:
        await _kill_process(proc)
        raise


async def read_document(
    path: Path,
    media_type: MediaType,
    limits: PdfLimits | None = None,
    *,
    timeout_seconds: float = SANDBOX_TIMEOUT_SECONDS,
    stop: asyncio.Event | None = None,
) -> list[Page]:
    """Read a document in a clean child process and return 1-indexed pages."""
    applied_limits = limits or PdfLimits()
    with tempfile.NamedTemporaryFile(prefix="margin-read-", suffix=".jsonl", delete=False) as tmp:
        output_path = Path(tmp.name)

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "margin.reading.sandbox",
            str(path),
            str(output_path),
            media_type,
            str(applied_limits.max_pages),
            str(applied_limits.max_characters),
            str(os.getpid()),
            str(timeout_seconds),
            env=_minimal_env(),
            start_new_session=True,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await _wait_for_child(proc, timeout_seconds, stop)

        if proc.returncode == 2:
            raw = output_path.read_text(encoding="utf-8").strip()
            reason = "The file could not be read safely."
            if raw:
                reason = str(json.loads(raw.splitlines()[0]).get("error", reason))
            raise UnreadableDocument(reason)
        if proc.returncode != 0:
            raise UnreadableDocument("The file could not be read safely.")

        pages: list[Page] = []
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            pages.append({"page": int(item["page"]), "text": str(item["text"])})
        if not pages:
            raise UnreadableDocument("No readable text was found in the file.")
        return pages
    finally:
        output_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(_run_child(sys.argv[1:]))
