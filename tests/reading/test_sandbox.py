"""Unit tests for sandboxed document reading, text decoding, and worker import isolation."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from margin.reading import sandbox
from margin.reading.pdf import PdfLimits, UnreadableDocument
from margin.reading.sandbox import SandboxStopped, read_document
from margin.reading.text import read_text

ROOT = Path(__file__).resolve().parents[2]


def test_text_file_must_be_utf8() -> None:
    pages = read_text(b"\xef\xbb\xbfHello world\r\nLine two", PdfLimits())
    assert pages == [{"page": 1, "text": "Hello world\nLine two"}]

    with pytest.raises(UnreadableDocument, match="UTF-8"):
        read_text(b"\xff\xfeinvalid", PdfLimits())
    with pytest.raises(UnreadableDocument, match="null"):
        read_text(b"abc\x00def", PdfLimits())


def test_hanging_pdf_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "hang.txt"
    sample.write_text("hello", encoding="utf-8")
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*args, **kwargs):
        del args
        return await real_exec(sys.executable, "-c", "import time; time.sleep(10)", **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(UnreadableDocument, match="too long"):
        asyncio.run(read_document(sample, "text/plain", timeout_seconds=0.2))


def test_crashing_reader_fails_safely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "crash.txt"
    sample.write_text("hello", encoding="utf-8")
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*args, **kwargs):
        del args
        return await real_exec(
            sys.executable,
            "-c",
            "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(UnreadableDocument, match="could not be read safely"):
        asyncio.run(read_document(sample, "text/plain", timeout_seconds=2.0))


def test_sandbox_env_excludes_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-key")
    monkeypatch.setenv("MARGIN_DATABASE_URL", "postgresql://secret")
    env = sandbox._minimal_env()
    assert "OPENAI_API_KEY" not in env
    assert "MARGIN_DATABASE_URL" not in env


def test_worker_does_not_import_flashrank() -> None:
    code = (
        "import sys; "
        "import margin.worker.loop, margin.imports.importing, margin.reading.sandbox; "
        "assert 'flashrank' not in sys.modules, 'flashrank imported'; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime imported'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_hanging_reader_stops_when_stop_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "hang.txt"
    sample.write_text("hello", encoding="utf-8")
    real_exec = asyncio.create_subprocess_exec
    started = asyncio.Event()

    async def fake_exec(*args, **kwargs):
        del args
        proc = await real_exec(sys.executable, "-c", "import time; time.sleep(10)", **kwargs)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def run() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(
            read_document(sample, "text/plain", timeout_seconds=10.0, stop=stop)
        )
        await started.wait()
        stop.set()
        with pytest.raises(SandboxStopped):
            await task

    asyncio.run(run())
