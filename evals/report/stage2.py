"""The fixed rule that decides whether Stage 2's storage may replace Stage 1's."""

import json
from pathlib import Path
from typing import Any

from evals import results
from evals.errors import InvalidRun

BEFORE = "baseline-tuning"
AFTER = "stage2-tuning"
SETUP = "hybrid-rerank"
QUESTION_COUNT = 188
MAX_DROP = 0.01
GATED_METRICS = ("recall@5", "recall@25")
# Means carry float noise; a drop of exactly 0.01 must pass.
_ROUNDING = 1e-9


def _load(results_dir: Path, name: str) -> dict[str, Any]:
    path = results_dir / f"{name}.json"
    if not path.exists():
        raise ValueError(f"{path.name} is missing; finish that run first")
    summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    settings = summary["provenance"]["settings"]
    if summary["status"] != "complete" or settings["partial"]:
        raise InvalidRun(f"{name} is not a complete run")
    if SETUP not in summary["setups"]:
        raise InvalidRun(f"{name} did not run {SETUP}")
    if settings["split"] != "tuning" or summary["setups"][SETUP]["question_count"] != (
        QUESTION_COUNT
    ):
        raise InvalidRun(f"{name} did not use the {QUESTION_COUNT} tuning questions")
    return summary


def _compared_inputs(summary: dict[str, Any]) -> dict[str, Any]:
    """Everything that must be equal, so that only the storage differs."""
    provenance = summary["provenance"]
    setup = provenance["settings"]["setups"][SETUP]
    return {
        **{key: provenance[key] for key in ("dataset_revision", "sample_hash", "sample_text_hash")},
        "embedding model": provenance["models"]["embedding"],
        "reranker": provenance["models"]["reranker"],
        "passage count": summary["chunk_count"],
        **{
            key: setup.get(key, False)
            for key in ("chunking", "tokenizer", "candidate_k", "keyword", "dense", "rerank")
        },
        "one search per question": not (setup.get("steps", False) or setup.get("expand", False)),
    }


def check_gate(*, results_dir: Path = results.RESULTS_DIR) -> dict[str, Any]:
    """Compare both runs, write stage2-gate.json and return it."""
    before, after = _load(results_dir, BEFORE), _load(results_dir, AFTER)
    old, new = _compared_inputs(before), _compared_inputs(after)
    different = [key for key in old if old[key] != new[key]]
    if different:
        raise InvalidRun(f"The runs differ in {', '.join(different)}, so they can't be compared")

    metrics = {}
    for name in GATED_METRICS:
        was = before["setups"][SETUP]["means"][name]
        now = after["setups"][SETUP]["means"][name]
        metrics[name] = {
            "before": was,
            "after": now,
            "passed": was - now <= MAX_DROP + _ROUNDING,
        }
    gate = {
        "status": "complete",
        "passed": all(row["passed"] for row in metrics.values()),
        "max_drop": MAX_DROP,
        "question_count": QUESTION_COUNT,
        "before": BEFORE,
        "after": AFTER,
        "after_commit": after["provenance"]["commit"],
        "metrics": metrics,
    }
    results.write_summary(results_dir / "stage2-gate.json", gate)
    return gate
