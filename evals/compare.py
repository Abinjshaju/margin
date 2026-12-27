"""Paired bootstrap comparison across two finished search run logs."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals import results
from evals.download import DEFAULT_DATA_DIR
from evals.metrics import RETRIEVAL_METRICS, paired_bootstrap


@dataclass(frozen=True)
class LoadedRun:
    fingerprint: str
    provenance: dict[str, Any]
    by_setup: dict[str, dict[str, dict[str, float]]]


def _load_finished_run(log_path: Path, expected_split: str) -> LoadedRun:
    if not log_path.exists():
        raise ValueError(f"Run log not found: {log_path}")
    records = results.read_jsonl(log_path)
    if not records or records[0].get("kind") != "run":
        raise ValueError(f"Run log is missing its header record: {log_path}")
    fp = str(records[0].get("fingerprint") or "")
    if not fp or any(row.get("fingerprint") != fp for row in records):
        raise ValueError(f"Run log has mismatched fingerprints: {log_path}")

    statuses = [row.get("status") for row in records if row.get("kind") == "status"]
    if not statuses or statuses[-1] != "complete":
        raise ValueError(f"Run log is not complete (status={statuses}): {log_path}")

    provenance = dict(records[0]["provenance"])
    settings = provenance.get("settings") or {}
    if settings.get("partial") is True:
        raise ValueError(f"Partial runs cannot be compared: {log_path}")
    if settings.get("split") != expected_split:
        raise ValueError(
            f"Run split {settings.get('split')!r} does not match {expected_split!r}: {log_path}"
        )

    by_setup: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in records:
        if row.get("kind") == "question":
            by_setup[str(row["setup"])][str(row["question_id"])] = dict(row["metrics"])
    if not by_setup:
        raise ValueError(f"Run log contains no scored questions: {log_path}")
    return LoadedRun(fingerprint=fp, provenance=provenance, by_setup=dict(by_setup))


def _validate_compatible(before_run: LoadedRun, after_run: LoadedRun) -> None:
    b_prov, a_prov = before_run.provenance, after_run.provenance
    for field in ("dataset_revision", "sample_hash"):
        if b_prov.get(field) != a_prov.get(field):
            raise ValueError(f"Runs differ in {field}: {b_prov.get(field)} != {a_prov.get(field)}")
    b_models = b_prov.get("models") or {}
    a_models = a_prov.get("models") or {}
    for key in ("embedding", "reranker"):
        if b_models.get(key) != a_models.get(key):
            raise ValueError(
                f"Runs differ in {key} model: {b_models.get(key)} != {a_models.get(key)}"
            )
    if set(before_run.by_setup) != set(after_run.by_setup):
        raise ValueError(
            f"Runs have different setups: "
            f"{sorted(before_run.by_setup)} != {sorted(after_run.by_setup)}"
        )
    for setup in sorted(before_run.by_setup):
        b_qids = set(before_run.by_setup[setup])
        a_qids = set(after_run.by_setup[setup])
        if b_qids != a_qids:
            raise ValueError(f"Setup {setup!r} has different question IDs between runs")


def _provenance_summary(run: LoadedRun) -> dict[str, Any]:
    prov = run.provenance
    return {
        "fingerprint": run.fingerprint,
        "commit": prov.get("commit"),
        "dataset_revision": prov.get("dataset_revision"),
        "sample_hash": prov.get("sample_hash"),
        "models": prov.get("models"),
        "settings": prov.get("settings"),
    }


def compare_runs(
    before: str,
    after: str,
    split: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = results.RESULTS_DIR,
) -> Path:
    """Compute paired bootstrap intervals between two finished search runs."""
    runs_dir = data_dir / "runs"
    before_run = _load_finished_run(runs_dir / f"{before}-{split}.jsonl", split)
    after_run = _load_finished_run(runs_dir / f"{after}-{split}.jsonl", split)
    _validate_compatible(before_run, after_run)

    setups: dict[str, Any] = {}
    all_qids: set[str] = set()
    for setup in sorted(before_run.by_setup):
        qids = sorted(before_run.by_setup[setup])
        all_qids.update(qids)
        metric_diffs: dict[str, dict[str, float]] = {}
        for metric in RETRIEVAL_METRICS:
            b_vals = [float(before_run.by_setup[setup][qid][metric]) for qid in qids]
            a_vals = [float(after_run.by_setup[setup][qid][metric]) for qid in qids]
            mean_diff, ci_low, ci_high = paired_bootstrap(b_vals, a_vals)
            metric_diffs[metric] = {
                "mean_diff": mean_diff,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        setups[setup] = {"question_count": len(qids), "metrics": metric_diffs}

    summary = {
        "status": "complete",
        "split": split,
        "before": before,
        "after": after,
        "question_count": len(all_qids),
        "before_provenance": _provenance_summary(before_run),
        "after_provenance": _provenance_summary(after_run),
        "setups": setups,
    }
    return results.write_summary(results_dir / f"{before}-vs-{after}-{split}.json", summary)
