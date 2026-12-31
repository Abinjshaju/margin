"""Load a running Compose stack and report times, peak memory and out-of-memory kills.

Adds 200 invented documents to the library of MARGIN_BENCHMARK_KEY, so use a new library.
Answers call the configured chat model. Run from the folder with docker-compose.yml:

    uv run --group evals python scripts/measure_stack.py [--project NAME]
"""

import argparse
import json
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from evals.live import LiveMargin

DOCUMENTS = 200
PARAGRAPHS = 40
SEARCHES = 50
SINGLE_ANSWERS = 30
PAIRED_ANSWERS = 10
SAMPLE_SECONDS = 1.0
UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
TOPICS = ("harbour", "orchard", "turbine", "archive", "quarry", "greenhouse", "depot", "ferry")


def _document(number: int) -> str:
    topic = TOPICS[number % len(TOPICS)]
    fact = f"Station {number} of the {topic} programme opened with {number * 7 + 3} lockers."
    filler = [
        f"In week {week}, the {topic} team of station {number} checked its equipment, trained new "
        f"staff, compared {week * number + 11} readings with last year and wrote down open tasks."
        for week in range(1, PARAGRAPHS)
    ]
    return "\n\n".join([fact, *filler])


def _question(number: int) -> str:
    return f"With how many lockers did station {number} open?"


def _run(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


class MemoryWatch(threading.Thread):
    """Keep each container's highest memory use, as `docker stats` counts it."""

    def __init__(self, containers: dict[str, str]) -> None:
        super().__init__(daemon=True)
        self.containers = containers
        self.peaks = dict.fromkeys(containers, 0)
        self.stop = threading.Event()

    def run(self) -> None:
        names = {identifier[:12]: service for service, identifier in self.containers.items()}
        while not self.stop.wait(SAMPLE_SECONDS):
            output = _run("docker", "stats", "--no-stream", "--format", "{{json .}}", *names)
            for line in output.splitlines():
                row = json.loads(line)
                match = re.match(r"([\d.]+)(\w+)", row["MemUsage"])
                assert match is not None
                service = names[row["ID"][:12]]
                used = int(float(match[1]) * UNITS[match[2]])
                self.peaks[service] = max(self.peaks[service], used)


def _failures(containers: dict[str, str]) -> list[str]:
    failures = []
    for service, identifier in containers.items():
        state = json.loads(_run("docker", "inspect", identifier))[0]
        events = _run("docker", "exec", identifier, "cat", "/sys/fs/cgroup/memory.events")
        kills = int(dict(line.split() for line in events.splitlines())["oom_kill"])
        if state["RestartCount"] or kills:
            failures.append(f"{service}: {state['RestartCount']} restarts, {kills} memory kills")
    return failures


def _show(label: str, seconds: list[float]) -> None:
    ordered = sorted(seconds)
    slowest = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    print(f"{label}: median {median(ordered):.2f} s, 95% within {slowest:.2f} s")


def _measure(margin: LiveMargin) -> None:
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for number in range(1, DOCUMENTS + 1):
            path = Path(folder) / f"station-{number:03}.txt"
            path.write_text(_document(number), encoding="utf-8")
            paths.append(path)
        started = time.monotonic()
        margin.wait_for([margin.start_upload(path) for path in paths])
        seconds = time.monotonic() - started
    print(f"Import: {DOCUMENTS} documents in {seconds:.0f} s, {DOCUMENTS / seconds:.1f} per second")

    def search(number: int) -> float:
        started = time.monotonic()
        margin.search(_question(number))
        return time.monotonic() - started

    _show("Search", [search(number) for number in range(1, SEARCHES + 1)])

    correct = 0

    def answer(number: int) -> float:
        nonlocal correct
        started = time.monotonic()
        text = margin.ask(_question(number)).answer
        correct += str(number * 7 + 3) in text.replace(",", "")
        return time.monotonic() - started

    _show("Answers, one at a time", [answer(n) for n in range(1, SINGLE_ANSWERS + 1)])
    paired = range(SINGLE_ANSWERS + 1, SINGLE_ANSWERS + PAIRED_ANSWERS + 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        _show("Answers, two at a time", list(pool.map(answer, paired)))
    print(f"Answers with the right number: {correct} of {SINGLE_ANSWERS + PAIRED_ANSWERS}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--project", help="Compose project name")
    args = parser.parse_args()
    compose = ["docker", "compose", *(["-p", args.project] if args.project else [])]
    services = _run(*compose, "ps", "--services").split()
    containers = {service: _run(*compose, "ps", "-q", service).strip() for service in services}

    watch = MemoryWatch(containers)
    watch.start()
    with LiveMargin.from_env() as margin:
        _measure(margin)
    watch.stop.set()
    watch.join()

    for service, peak in watch.peaks.items():
        print(f"Peak memory, {service}: {peak / 1024**2:.0f} MB")
    print(f"Peak memory, sum of all: {sum(watch.peaks.values()) / 1024**2:.0f} MB")
    failures = _failures(containers)
    print("\n".join(failures) if failures else "No restarts and no memory kills")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
