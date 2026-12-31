"""Paired bootstrap comparison across two finished search run logs."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals import results
from evals.config import DEFAULT_DATA_DIR
from evals.metrics import RETRIEVAL_METRICS, paired_bootstrap


@dataclass(frozen=True)
class LoadedRun:
    fingerprint: str
    provenance: dict[str, Any]
    by_setup: dict[str, dict[str, dict[str, float]]]


def _load_finished_run(log_path: Path, expected_split: str) -> LoadedRun:
    fp, provenance, items = results.load_finished_log(
        log_path, "question", lambda row: (str(row["setup"]), str(row["question_id"]))
    )
    settings = provenance.get("settings") or {}
    if settings.get("partial") is True:
        raise ValueError(f"Partial runs cannot be compared: {log_path}")
    if settings.get("split") != expected_split:
        raise ValueError(
            f"Run split {settings.get('split')!r} does not match {expected_split!r}: {log_path}"
        )

    by_setup: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in items:
        metrics = row.get("metrics")
        if not isinstance(metrics, dict) or any(
            not isinstance(metrics.get(m), (int, float)) for m in RETRIEVAL_METRICS
        ):
            raise ValueError(f"Run log question row is missing required metrics: {log_path}")
        by_setup[str(row["setup"])][str(row["question_id"])] = {
            **{m: float(metrics[m]) for m in RETRIEVAL_METRICS},
            **(
                {"passage_recall@5": float(metrics["passage_recall@5"])}
                if isinstance(metrics.get("passage_recall@5"), (int, float))
                else {}
            ),
        }
    if not by_setup:
        raise ValueError(f"Run log contains no scored questions: {log_path}")
    return LoadedRun(fingerprint=fp, provenance=provenance, by_setup=dict(by_setup))


def _validate_compatible(before_run: LoadedRun, after_run: LoadedRun) -> None:
    b_prov, a_prov = before_run.provenance, after_run.provenance
    for field in ("dataset_revision", "sample_hash", "sample_text_hash", "provider_fingerprint"):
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
    summary: dict[str, Any] = {
        "fingerprint": run.fingerprint,
        "commit": prov.get("commit"),
        "dataset_revision": prov.get("dataset_revision"),
        "sample_hash": prov.get("sample_hash"),
        "models": prov.get("models"),
        "settings": prov.get("settings"),
    }
    for field in ("sample_text_hash", "provider_fingerprint"):
        if field in prov:
            summary[field] = prov[field]
    return summary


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
        metric_names = list(RETRIEVAL_METRICS)
        if all(
            "passage_recall@5" in before_run.by_setup[setup][qid]
            and "passage_recall@5" in after_run.by_setup[setup][qid]
            for qid in qids
        ):
            metric_names.append("passage_recall@5")
        for metric in metric_names:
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
