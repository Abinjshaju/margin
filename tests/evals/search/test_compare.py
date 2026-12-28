from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.identity import fingerprint
from evals.search.compare import compare_runs


def _identity(
    *,
    commit: str = "abc1234",
    dataset_revision: str = "rev1",
    sample_hash: str = "shash1",
    sample_text_hash: str | None = "thash1",
    provider_fingerprint: str | None = "pfp1",
    embedding: str = "nomic-embed-text",
    reranker: str = "ms-marco-MiniLM-L-12-v2",
    split: str = "tuning",
    variant: str = "baseline",
    partial: bool = False,
) -> dict[str, Any]:
    prov: dict[str, Any] = {
        "commit": commit,
        "dataset_revision": dataset_revision,
        "sample_hash": sample_hash,
        "models": {"embedding": embedding, "reranker": reranker},
        "settings": {
            "split": split,
            "variant": variant,
            "partial": partial,
            "chunking": "chars-4000",
            "tokenizer": "whitespace",
        },
    }
    if sample_text_hash is not None:
        prov["sample_text_hash"] = sample_text_hash
    if provider_fingerprint is not None:
        prov["provider_fingerprint"] = provider_fingerprint
    return prov


def _write_log(
    path: Path,
    identity: dict[str, Any],
    rows: list[tuple[str, str, dict[str, float]]],
    *,
    status: str | None = "complete",
) -> str:
    fp = fingerprint(identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = [
        {"kind": "run", "provenance": identity, "fingerprint": fp},
    ]
    for qid, setup, metrics in rows:
        records.append(
            {
                "kind": "question",
                "question_id": qid,
                "setup": setup,
                "type": "basic",
                "metrics": metrics,
                "distinct_documents": 5,
                "fingerprint": fp,
            }
        )
    if status is not None:
        records.append({"kind": "status", "status": status, "fingerprint": fp})
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    return fp


def _base_rows(offset: float = 0.0) -> list[tuple[str, str, dict[str, float]]]:
    rows = []
    for i in range(6):
        base = 0.5 + 0.05 * (i % 3) + offset
        rows.append(
            (
                f"q{i}",
                "hybrid-rerank",
                {
                    "recall@5": min(1.0, base),
                    "recall@25": min(1.0, base + 0.1),
                    "mrr@10": min(1.0, base),
                    "ndcg@10": min(1.0, base),
                },
            )
        )
    return rows


def test_compare_runs_writes_paired_intervals_across_commits(tmp_path: Path) -> None:
    before_id = _identity(commit="commit-a", variant="baseline")
    after_id = _identity(commit="commit-b", variant="final")
    fp_b = _write_log(tmp_path / "runs" / "baseline-tuning.jsonl", before_id, _base_rows(0.0))
    fp_a = _write_log(tmp_path / "runs" / "final-tuning.jsonl", after_id, _base_rows(0.2))

    out_path = compare_runs(
        "baseline", "final", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
    )
    assert out_path.name == "baseline-vs-final-tuning.json"
    data = json.loads(out_path.read_text())

    assert data["status"] == "complete"
    assert data["before_provenance"]["fingerprint"] == fp_b
    assert data["before_provenance"]["commit"] == "commit-a"
    assert data["before_provenance"]["sample_text_hash"] == "thash1"
    assert data["before_provenance"]["provider_fingerprint"] == "pfp1"
    assert data["after_provenance"]["fingerprint"] == fp_a
    assert data["after_provenance"]["commit"] == "commit-b"
    assert data["after_provenance"]["sample_text_hash"] == "thash1"
    assert data["after_provenance"]["provider_fingerprint"] == "pfp1"
    hr = data["setups"]["hybrid-rerank"]
    assert hr["question_count"] == 6
    assert set(hr["metrics"]) == {"recall@5", "recall@25", "mrr@10", "ndcg@10"}
    assert hr["metrics"]["recall@5"]["mean_diff"] > 0
    assert hr["metrics"]["recall@5"]["ci_low"] <= hr["metrics"]["recall@5"]["mean_diff"]
    assert hr["metrics"]["recall@5"]["mean_diff"] <= hr["metrics"]["recall@5"]["ci_high"]


@pytest.mark.parametrize("bad_status", ["invalid", "partial", None])
def test_compare_runs_refuses_invalid_partial_or_unfinished(
    tmp_path: Path, bad_status: str | None
) -> None:
    _write_log(
        tmp_path / "runs" / "baseline-tuning.jsonl",
        _identity(variant="baseline"),
        _base_rows(),
        status=bad_status,
    )
    _write_log(
        tmp_path / "runs" / "final-tuning.jsonl",
        _identity(variant="final"),
        _base_rows(0.1),
        status="complete",
    )

    with pytest.raises(ValueError):
        compare_runs(
            "baseline", "final", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
        )


@pytest.mark.parametrize(
    "override",
    [
        {"dataset_revision": "rev2"},
        {"sample_hash": "shash2"},
        {"sample_text_hash": "thash2"},
        {"sample_text_hash": None},
        {"provider_fingerprint": "pfp2"},
        {"provider_fingerprint": None},
        {"embedding": "text-embedding-3-small"},
        {"reranker": "other-reranker"},
    ],
)
def test_compare_runs_refuses_mismatched_dataset_sample_or_models(
    tmp_path: Path, override: dict[str, str | None]
) -> None:
    _write_log(
        tmp_path / "runs" / "baseline-tuning.jsonl",
        _identity(variant="baseline"),
        _base_rows(),
    )
    _write_log(
        tmp_path / "runs" / "final-tuning.jsonl",
        _identity(variant="final", **override),
        _base_rows(0.1),
    )

    with pytest.raises(ValueError):
        compare_runs(
            "baseline", "final", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
        )


def test_compare_runs_refuses_mismatched_questions(tmp_path: Path) -> None:
    _write_log(
        tmp_path / "runs" / "baseline-tuning.jsonl",
        _identity(variant="baseline"),
        _base_rows(),
    )
    _write_log(
        tmp_path / "runs" / "final-tuning.jsonl",
        _identity(variant="final"),
        _base_rows()[:-1],
    )

    with pytest.raises(ValueError):
        compare_runs(
            "baseline", "final", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
        )


def test_compare_runs_includes_passage_recall_when_present_and_omits_when_absent(
    tmp_path: Path,
) -> None:
    rows_a = [
        (qid, setup, {**metrics, "passage_recall@5": 0.4})
        for qid, setup, metrics in _base_rows(0.0)
    ]
    rows_b = [
        (qid, setup, {**metrics, "passage_recall@5": 0.8})
        for qid, setup, metrics in _base_rows(0.2)
    ]
    _write_log(tmp_path / "runs" / "b1-tuning.jsonl", _identity(variant="b1"), rows_a)
    _write_log(tmp_path / "runs" / "b2-tuning.jsonl", _identity(variant="b2"), rows_b)

    both_path = compare_runs(
        "b1", "b2", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
    )
    both_data = json.loads(both_path.read_text())
    assert "passage_recall@5" in both_data["setups"]["hybrid-rerank"]["metrics"]
    assert both_data["setups"]["hybrid-rerank"]["metrics"]["passage_recall@5"][
        "mean_diff"
    ] == pytest.approx(0.4)

    # One old log without passage_recall@5 -> omitted cleanly
    _write_log(tmp_path / "runs" / "old-tuning.jsonl", _identity(variant="old"), _base_rows(0.0))
    mixed_path = compare_runs(
        "old", "b2", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
    )
    mixed_data = json.loads(mixed_path.read_text())
    assert "passage_recall@5" not in mixed_data["setups"]["hybrid-rerank"]["metrics"]


def test_compare_runs_refuses_tampered_fingerprint_matching_rows(tmp_path: Path) -> None:
    _write_log(
        tmp_path / "runs" / "baseline-tuning.jsonl",
        _identity(variant="baseline"),
        _base_rows(),
    )
    after_path = tmp_path / "runs" / "final-tuning.jsonl"
    _write_log(after_path, _identity(variant="final"), _base_rows(0.1))
    records = [json.loads(line) for line in after_path.read_text().splitlines()]
    for rec in records:
        rec["fingerprint"] = "forged-uniform-fp"
    after_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))

    with pytest.raises(ValueError, match="fingerprint"):
        compare_runs(
            "baseline", "final", "tuning", data_dir=tmp_path, results_dir=tmp_path / "results"
        )
