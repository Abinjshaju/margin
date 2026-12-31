import copy
import json
from pathlib import Path

import pytest

from evals import results
from evals.errors import InvalidRun
from evals.report.stage2 import check_gate

BASELINE = json.loads((results.RESULTS_DIR / "baseline-tuning.json").read_text(encoding="utf-8"))
MEANS = BASELINE["setups"]["hybrid-rerank"]["means"]


def _write_runs(directory: Path, change=lambda after: None) -> None:
    after = copy.deepcopy(BASELINE)
    change(after)
    for name, summary in (("baseline-tuning", BASELINE), ("stage2-tuning", after)):
        (directory / f"{name}.json").write_text(json.dumps(summary), encoding="utf-8")


def _drop(metric: str, amount: float):
    def change(after) -> None:
        after["setups"]["hybrid-rerank"]["means"][metric] = MEANS[metric] - amount

    return change


@pytest.mark.parametrize("metric", ["recall@5", "recall@25"])
@pytest.mark.parametrize("amount, passed", [(-0.05, True), (0.01, True), (0.0101, False)])
def test_a_drop_of_more_than_a_hundredth_fails(tmp_path, metric, amount, passed) -> None:
    _write_runs(tmp_path, _drop(metric, amount))
    gate = check_gate(results_dir=tmp_path)
    assert gate["passed"] is passed
    assert gate["metrics"][metric]["passed"] is passed
    assert json.loads((tmp_path / "stage2-gate.json").read_text())["passed"] is passed


def _set(*path: str, value):
    def change(after) -> None:
        target = after
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


SETUP = ("provenance", "settings", "setups", "hybrid-rerank")


@pytest.mark.parametrize(
    "change",
    [
        _set("status", value="partial"),
        _set("provenance", "settings", "partial", value=True),
        _set("provenance", "settings", "split", value="heldout"),
        _set("setups", "hybrid-rerank", "question_count", value=187),
        _set("provenance", "dataset_revision", value="other"),
        _set("provenance", "sample_hash", value="other"),
        _set("provenance", "sample_text_hash", value="other"),
        _set("provenance", "models", "embedding", value="other"),
        _set("provenance", "models", "reranker", value="other"),
        _set("chunk_count", value=1),
        _set(*SETUP, "candidate_k", value=50),
        _set(*SETUP, "steps", value=True),
        _set(*SETUP, "expand", value=True),
    ],
)
def test_runs_that_differ_in_more_than_storage_are_refused(tmp_path, change) -> None:
    _write_runs(tmp_path, change)
    with pytest.raises(InvalidRun):
        check_gate(results_dir=tmp_path)
    assert not (tmp_path / "stage2-gate.json").exists()


def test_a_missing_run_says_which_one(tmp_path) -> None:
    with pytest.raises(ValueError, match="baseline-tuning.json is missing"):
        check_gate(results_dir=tmp_path)
