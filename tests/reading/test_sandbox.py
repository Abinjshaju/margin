"""Unit tests for sandboxed document reading, text decoding, and worker import isolation."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from margin.reading.pdf import PdfLimits, UnreadableDocument
from margin.reading.sandbox import SandboxStopped, _run_child, read_document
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


def test_sandbox_env_excludes_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-key")
    monkeypatch.setenv("MARGIN_DATABASE_URL", "postgresql://secret")
    sample = tmp_path / "env.txt"
    sample.write_text("hello env", encoding="utf-8")

    captured: dict[str, object] = {}
    real_exec = asyncio.create_subprocess_exec

    async def spy_exec(*args, **kwargs):
        captured["env"] = kwargs.get("env")
        captured["start_new_session"] = kwargs.get("start_new_session")
        return await real_exec(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_exec)
    pages = asyncio.run(read_document(sample, "text/plain", timeout_seconds=2.0))
    assert pages == [{"page": 1, "text": "hello env"}]
    env = captured["env"]
    assert isinstance(env, dict)
    assert "OPENAI_API_KEY" not in env
    assert "MARGIN_DATABASE_URL" not in env
    assert captured["start_new_session"] is True


def test_reader_child_needs_the_parent_and_time_limit(tmp_path: Path) -> None:
    sample = tmp_path / "in.txt"
    sample.write_text("hello", encoding="utf-8")
    output = tmp_path / "out.jsonl"

    assert _run_child([str(sample), str(output), "text/plain", "10", "1000"]) == 1
    assert not output.exists()


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_child_exits_when_parent_is_killed(tmp_path: Path) -> None:
    # A FIFO with no writer keeps a real reader child blocked while it opens its input.
    blocked_input = tmp_path / "never.txt"
    os.mkfifo(blocked_input)
    pid_file = tmp_path / "child.pid"
    parent_script = (
        "import asyncio\n"
        "from pathlib import Path\n"
        "from margin.reading.sandbox import read_document\n"
        "async def main():\n"
        "    real_exec = asyncio.create_subprocess_exec\n"
        "    async def recording_exec(*args, **kwargs):\n"
        "        proc = await real_exec(*args, **kwargs)\n"
        f"        Path({str(pid_file) + '.part'!r}).write_text(str(proc.pid))\n"
        f"        Path({str(pid_file) + '.part'!r}).rename({str(pid_file)!r})\n"
        "        return proc\n"
        "    asyncio.create_subprocess_exec = recording_exec\n"
        f"    await read_document(Path({str(blocked_input)!r}), 'text/plain', timeout_seconds=30)\n"
        "asyncio.run(main())\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHON_DOTENV_DISABLED": "1",
            "PYTHONPATH": str(ROOT),
            "TMPDIR": str(tmp_path),
        },
    )
    child_pid = None
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        time.sleep(1.0)
        assert _is_running(child_pid)

        parent.kill()
        parent.wait(timeout=5)

        exit_deadline = time.monotonic() + 3.0
        while _is_running(child_pid) and time.monotonic() < exit_deadline:
            time.sleep(0.05)
        assert not _is_running(child_pid)
    finally:
        parent.kill()
        parent.wait(timeout=5)
        if child_pid is not None and _is_running(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_group_signal_does_not_kill_sandbox_child(tmp_path: Path) -> None:
    sample = tmp_path / "slow.txt"
    sample.write_text("group safe", encoding="utf-8")
    script = (
        "import asyncio, os, signal\n"
        "from pathlib import Path\n"
        "from margin.reading.sandbox import read_document\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "async def main():\n"
        "    real_exec = asyncio.create_subprocess_exec\n"
        "    async def signalling_exec(*args, **kwargs):\n"
        "        proc = await real_exec(*args, **kwargs)\n"
        "        os.killpg(os.getpid(), signal.SIGTERM)\n"
        "        return proc\n"
        "    asyncio.create_subprocess_exec = signalling_exec\n"
        f"    p = Path({str(sample)!r})\n"
        "    pages = await read_document(p, 'text/plain', timeout_seconds=5.0)\n"
        "    assert pages[0]['text'] == 'group safe'\n"
        "asyncio.run(main())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1", "PYTHONPATH": str(ROOT)},
        start_new_session=True,
    )
    assert proc.wait(timeout=5) == 0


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
