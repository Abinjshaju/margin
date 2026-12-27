"""Blinded human label export (formula-safe CSV) and agreement/kappa scoring."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals import results
from evals.config import DEFAULT_SEED
from evals.dataset import load_questions
from evals.download import DEFAULT_DATA_DIR

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_TRUE_VALUES = {"true", "yes", "1", "y"}
_FALSE_VALUES = {"false", "no", "0", "n"}


def _csv_safe(text: str) -> str:
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def _load_finished_grades(
    data_dir: Path, before: str, after: str
) -> tuple[str, str, list[dict[str, Any]]]:
    path = data_dir / "runs" / f"{before}-vs-{after}-grades.jsonl"
    if not path.exists():
        raise ValueError(f"Grades log not found: {path}")
    records = results.read_jsonl(path)
    if not records:
        raise ValueError("Grades log is empty")
    statuses = [row.get("status") for row in records if row.get("kind") == "status"]
    if not statuses or statuses[-1] != "complete":
        raise ValueError(f"Grades log is not complete (status: {statuses})")
    fingerprint = str(records[0]["fingerprint"])
    judge_model = str(records[0]["provenance"]["judge_model"])
    grades = [row for row in records if row.get("kind") == "grade"]
    return fingerprint, judge_model, grades


def _load_answer_texts(data_dir: Path, variant: str) -> dict[str, str]:
    path = data_dir / "runs" / f"{variant}-answers.jsonl"
    return {
        row["question_id"]: str(row["answer"])
        for row in results.read_jsonl(path)
        if row.get("kind") == "answer"
    }


def _select_stratified(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row["variant"], row["type"])].append(row)
    rng = random.Random(seed)
    ordered_keys = sorted(buckets)
    for key in ordered_keys:
        buckets[key].sort(key=lambda r: r["answer_id"])
        rng.shuffle(buckets[key])

    selected: list[dict[str, Any]] = []
    while len(selected) < min(count, len(rows)):
        progressed = False
        for key in ordered_keys:
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop(0))
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def export_labels(
    before: str,
    after: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    count: int = 50,
    seed: int = DEFAULT_SEED,
) -> Path:
    labels_path = data_dir / "labels.csv"
    if labels_path.exists():
        with labels_path.open(newline="", encoding="utf-8") as stream:
            for existing in csv.DictReader(stream):
                if (existing.get("human_correct") or "").strip() or (
                    existing.get("human_declined") or ""
                ).strip():
                    raise ValueError(
                        "labels.csv already contains human answers; refusing to overwrite"
                    )

    _, _, all_grades = _load_finished_grades(data_dir, before, after)
    grade_rows = [r for r in all_grades if not r["failed"]]
    questions = {q.id: q for q in load_questions(data_dir, "heldout")}
    answer_texts = {
        before: _load_answer_texts(data_dir, before),
        after: _load_answer_texts(data_dir, after),
    }
    picked = _select_stratified(grade_rows, count, seed)
    fieldnames = [
        "answer_id",
        "question",
        "reference_answer",
        "facts",
        "answer",
        "human_correct",
        "human_declined",
    ]
    with labels_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in picked:
            q = questions[row["question_id"]]
            facts_str = "\n".join(f"{i}. {f}" for i, f in enumerate(q.answer_facts, 1))
            ans_text = answer_texts[row["variant"]][row["question_id"]]
            writer.writerow(
                {
                    "answer_id": row["answer_id"],
                    "question": _csv_safe(q.text),
                    "reference_answer": _csv_safe(q.gold_answer),
                    "facts": _csv_safe(facts_str),
                    "answer": _csv_safe(ans_text),
                    "human_correct": "",
                    "human_declined": "",
                }
            )
    meta_path = data_dir / "labels.meta.json"
    meta_path.write_text(json.dumps({"exported_ids": [r["answer_id"] for r in picked]}, indent=2))
    return labels_path


def _parse_bool(raw: str | None, column: str, answer_id: str) -> bool:
    cleaned = (raw or "").strip().lower()
    if cleaned in _TRUE_VALUES:
        return True
    if cleaned in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid {column} value {raw!r} for answer_id {answer_id}")


def _cohens_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    p_o = sum(1 for a, b in pairs if a == b) / n
    p_yes_1 = sum(1 for a, _ in pairs if a) / n
    p_yes_2 = sum(1 for _, b in pairs if b) / n
    p_e = p_yes_1 * p_yes_2 + (1 - p_yes_1) * (1 - p_yes_2)
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def compute_agreement(
    before: str,
    after: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Path:
    labels_path = data_dir / "labels.csv"
    if not labels_path.exists():
        raise ValueError(f"labels.csv not found in {data_dir}")
    fingerprint, judge_model, all_grades = _load_finished_grades(data_dir, before, after)
    grades_by_id = {
        row["answer_id"]: row
        for row in all_grades
        if not row["failed"] and row["grade"] is not None
    }
    correct_pairs: list[tuple[bool, bool]] = []
    declined_pairs: list[tuple[bool, bool]] = []
    seen_ids: list[str] = []
    with labels_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            aid = (row.get("answer_id") or "").strip()
            if aid in seen_ids:
                raise ValueError(f"Duplicate answer_id in labels.csv: {aid}")
            seen_ids.append(aid)
            if aid not in grades_by_id:
                raise ValueError(f"Unknown or failed answer_id in labels.csv: {aid}")
            judge_grade = grades_by_id[aid]["grade"]
            h_correct = _parse_bool(row.get("human_correct"), "human_correct", aid)
            h_declined = _parse_bool(row.get("human_declined"), "human_declined", aid)
            correct_pairs.append((bool(judge_grade["correct"]), h_correct))
            declined_pairs.append((bool(judge_grade["declined"]), h_declined))
    if not seen_ids:
        raise ValueError("labels.csv contains no rows")
    meta_path = data_dir / "labels.meta.json"
    if meta_path.exists():
        expected_ids = set(json.loads(meta_path.read_text())["exported_ids"])
        if set(seen_ids) != expected_ids:
            raise ValueError("labels.csv answer IDs do not match the exported set")

    summary = {
        "status": "complete",
        "grades_fingerprint": fingerprint,
        "judge_model": judge_model,
        "count": len(correct_pairs),
        "correct": {
            "agreement_rate": sum(1 for a, b in correct_pairs if a == b) / len(correct_pairs),
            "cohens_kappa": _cohens_kappa(correct_pairs),
        },
        "declined": {
            "agreement_rate": sum(1 for a, b in declined_pairs if a == b) / len(declined_pairs),
            "cohens_kappa": _cohens_kappa(declined_pairs),
        },
    }
    return results.write_summary(
        results.RESULTS_DIR / f"{before}-vs-{after}-agreement.json", summary
    )
