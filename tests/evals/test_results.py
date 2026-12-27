from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.results import RunLog, load_finished_log


def _identity() -> dict[str, Any]:
    return {
        "commit": "abc1234",
        "dataset_revision": "rev1",
        "sample_hash": "shash1",
        "models": {"embedding": "nomic-embed-text", "reranker": "ms-marco-MiniLM-L-12-v2"},
        "settings": {"split": "tuning", "variant": "baseline"},
    }


def _question_row(qid: str, setup: str = "hybrid-rerank") -> dict[str, Any]:
    return {
        "kind": "question",
        "question_id": qid,
        "setup": setup,
        "type": "basic",
        "metrics": {"recall@5": 1.0, "recall@25": 1.0, "mrr@10": 1.0, "ndcg@10": 1.0},
        "distinct_documents": 1,
    }


def test_load_finished_log_accepts_valid_resumed_log(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    first = RunLog(log_path, _identity())
    first.append(_question_row("q1"))

    resumed = RunLog(log_path, _identity())
    assert ("q1", "hybrid-rerank") in resumed.finished
    resumed.append(_question_row("q2"))
    resumed.append({"kind": "status", "status": "complete"})

    fp, prov, items = load_finished_log(
        log_path, "question", lambda r: (str(r["setup"]), str(r["question_id"]))
    )
    assert fp == first.fingerprint
    assert prov["commit"] == "abc1234"
    assert [row["question_id"] for row in items] == ["q1", "q2"]


def test_load_finished_log_refuses_changed_header_provenance(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    log = RunLog(log_path, _identity())
    log.append(_question_row("q1"))
    log.append({"kind": "status", "status": "complete"})

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    rows[0]["provenance"]["commit"] = "tampered"
    log_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    with pytest.raises(ValueError, match="fingerprint"):
        load_finished_log(log_path, "question", lambda r: (str(r["setup"]), str(r["question_id"])))


def test_load_finished_log_refuses_row_after_completion(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    log = RunLog(log_path, _identity())
    log.append(_question_row("q1"))
    log.append({"kind": "status", "status": "complete"})
    log.append(_question_row("q2"))

    with pytest.raises(ValueError, match="complete"):
        load_finished_log(log_path, "question", lambda r: (str(r["setup"]), str(r["question_id"])))


def test_load_finished_log_refuses_mixed_fingerprint_and_duplicates(tmp_path: Path) -> None:
    log_path = tmp_path / "mixed.jsonl"
    log = RunLog(log_path, _identity())
    log.append(_question_row("q1"))
    log.append({"kind": "status", "status": "complete"})

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    rows[1]["fingerprint"] = "other-fp"
    log_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    with pytest.raises(ValueError, match="mismatched"):
        load_finished_log(log_path, "question", lambda r: (str(r["setup"]), str(r["question_id"])))

    dup_path = tmp_path / "dup.jsonl"
    dup_log = RunLog(dup_path, _identity())
    dup_log.append(_question_row("q1"))
    dup_log.append(_question_row("q1"))
    dup_log.append({"kind": "status", "status": "complete"})

    with pytest.raises(ValueError, match="Duplicate"):
        load_finished_log(dup_path, "question", lambda r: (str(r["setup"]), str(r["question_id"])))


def test_load_finished_log_refuses_non_mapping_header_provenance(tmp_path: Path) -> None:
    log_path = tmp_path / "bad_prov.jsonl"
    log_path.write_text(json.dumps({"kind": "run", "fingerprint": "fp", "provenance": None}) + "\n")
    with pytest.raises(ValueError, match="provenance"):
        load_finished_log(log_path, "question", lambda r: (str(r["setup"]), str(r["question_id"])))
