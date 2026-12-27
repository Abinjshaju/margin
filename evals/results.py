"""Fingerprint-checked append-only progress and complete-run summaries."""

import json
import os
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

from evals import scoring
from evals.identity import fingerprint

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def read_jsonl(path: Path, *, truncate_torn: bool = False) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        lines.pop()
    records: list[dict[str, Any]] = [json.loads(line) for line in lines]
    if truncate_torn:
        # Remove torn bytes before appending, otherwise the next record would join them.
        with path.open("r+b") as stream:
            stream.truncate(sum(map(len, lines)))
    return records


def load_finished_log(
    path: Path, item_kind: str, key_fn: Callable[[dict[str, Any]], Hashable]
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Validate header, per-row fingerprints, final complete status, and item uniqueness."""
    if not path.exists():
        raise ValueError(f"Run log not found: {path}")
    records = read_jsonl(path)
    if (
        not records
        or records[0].get("kind") != "run"
        or not isinstance(records[0].get("provenance"), dict)
    ):
        raise ValueError(f"Run log header provenance must be a mapping: {path}")
    fp = str(records[0].get("fingerprint") or "")
    if not fp or any(row.get("fingerprint") != fp for row in records):
        raise ValueError(f"Run log has mismatched fingerprints: {path}")
    statuses = [row.get("status") for row in records if row.get("kind") == "status"]
    if (
        not statuses
        or statuses[-1] != "complete"
        or records[-1].get("kind") != "status"
        or records[-1].get("status") != "complete"
    ):
        raise ValueError(f"Run log is not complete (status={statuses}): {path}")
    if fp != fingerprint(records[0]["provenance"]):
        raise ValueError(f"Run log fingerprint does not match provenance: {path}")

    items: list[dict[str, Any]] = []
    seen: set[Hashable] = set()
    for row in records:
        if row.get("kind") == item_kind:
            key = key_fn(row)
            if key in seen:
                raise ValueError(f"Duplicate {item_kind} record {key!r} in {path}")
            seen.add(key)
            items.append(row)
    return fp, dict(records[0]["provenance"]), items


class RunLog:
    def __init__(self, path: Path, identity: dict[str, Any]) -> None:
        self.path, self.identity = path, identity
        self.fingerprint = fingerprint(identity)
        self.rows: list[dict[str, Any]] = []
        self.finished: set[tuple[str, str]] = set()
        self.status = "running"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self._restore()
        else:
            self.append({"kind": "run", "provenance": identity})

    def _restore(self) -> None:
        records = read_jsonl(self.path, truncate_torn=True)
        if not records or records[0].get("fingerprint") != self.fingerprint:
            raise ValueError("Run fingerprint differs; use a different variant for changed inputs")
        if any(row.get("fingerprint") != self.fingerprint for row in records):
            raise ValueError("Raw result contains a mismatched fingerprint")
        for row in records:
            self._remember(row)
        if self.status == "invalid":
            raise scoring.InvalidRun("This run is invalid; it cannot resume or produce a summary")

    def _remember(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        if row["kind"] == "question":
            self.finished.add((row["question_id"], row["setup"]))
        if row["kind"] == "status":
            self.status = row["status"]

    def append(self, row: Mapping[str, object]) -> None:
        record = {**row, "fingerprint": self.fingerprint}
        if row["kind"] in {"question", "speed"}:
            record["provenance"] = self.identity
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._remember(record)

    def invalidate(self, reason: str) -> None:
        self.append({"kind": "status", "status": "invalid", "reason": reason})


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = rows[0]["metrics"].keys()
    distinct = [row["distinct_documents"] for row in rows]
    return {
        "question_count": len(rows),
        "means": {name: fmean(row["metrics"][name] for row in rows) for name in names},
        "distinct_documents": {"mean": fmean(distinct), "min": min(distinct), "max": max(distinct)},
    }


def summarize(
    log: RunLog, index_stats: dict[str, Any], speed: dict[str, Any], skipped: int
) -> dict[str, Any]:
    if log.status == "invalid":
        raise scoring.InvalidRun("Invalid runs cannot produce a summary")
    if log.status not in {"complete", "partial"}:
        raise ValueError("Only finished runs can produce a summary")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in log.rows:
        if row["kind"] == "question":
            groups[row["setup"]].append(row)
    setups = {}
    for setup, rows in sorted(groups.items()):
        kinds = sorted({row["type"] for row in rows})
        setups[setup] = {
            **_aggregate(rows),
            "by_type": {
                kind: _aggregate([row for row in rows if row["type"] == kind]) for kind in kinds
            },
        }
    return {
        "status": log.status,
        "provenance": log.identity,
        "setups": setups,
        "question_count": len(
            {row["question_id"] for row in log.rows if row["kind"] == "question"}
        ),
        "skipped_count": skipped,
        "speed": speed,
        **index_stats,
    }


def write_summary(path: Path, summary: dict[str, Any]) -> Path:
    if summary["status"] == "invalid":
        raise scoring.InvalidRun("Invalid runs cannot be published")
    if summary["status"] == "partial" and path.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise ValueError("Partial runs cannot write a committed summary")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    partial.replace(path)
    return path
