"""Blinded human label export (formula-safe CSV) and agreement/kappa scoring."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals import results
from evals.config import DEFAULT_DATA_DIR, DEFAULT_SEED
from evals.dataset.loading import load_questions

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_TRUE_VALUES = {"true", "yes", "1", "y"}
_FALSE_VALUES = {"false", "no", "0", "n"}
_LABEL_FIELDS = [
    "answer_id",
    "question",
    "reference_answer",
    "facts",
    "answer",
    "human_correct",
    "human_declined",
]


def _csv_safe(text: str) -> str:
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def _load_finished_grades(
    data_dir: Path, before: str, after: str
) -> tuple[str, str, dict[str, Any], list[dict[str, Any]]]:
    path = data_dir / "runs" / f"{before}-vs-{after}-grades.jsonl"
    fingerprint, prov, grades = results.load_finished_log(
        path, "grade", lambda row: (str(row["variant"]), str(row["question_id"]))
    )
    judge_model = str(prov["judge_model"])
    return fingerprint, judge_model, prov, grades


def _load_answer_texts(data_dir: Path, variant: str) -> tuple[str, dict[str, str]]:
    path = data_dir / "runs" / f"{variant}-answers.jsonl"
    fp, prov, item_rows = results.load_finished_log(
        path, "answer", lambda row: str(row["question_id"])
    )
    split = (prov.get("settings") or {}).get("split", "heldout")
    if split != "heldout":
        raise ValueError(
            f"Answer log for {variant} is from split {split!r}; "
            "labels accepts held-out answers only"
        )
    return fp, {str(row["question_id"]): str(row["answer"]) for row in item_rows}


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


def _ensure_no_human_edits(labels_path: Path) -> None:
    if not labels_path.exists():
        return
    with labels_path.open(newline="", encoding="utf-8") as stream:
        for existing in csv.DictReader(stream):
            if (existing.get("human_correct") or "").strip() or (
                existing.get("human_declined") or ""
            ).strip():
                raise ValueError("labels.csv already contains human answers; refusing to overwrite")


def export_labels(
    before: str,
    after: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    count: int = 50,
    seed: int = DEFAULT_SEED,
) -> Path:
    labels_path = data_dir / "labels.csv"
    _ensure_no_human_edits(labels_path)
    fingerprint, _, grade_prov, all_grades = _load_finished_grades(data_dir, before, after)
    grade_rows = [r for r in all_grades if not r["failed"]]
    questions = {q.id: q for q in load_questions(data_dir, "heldout")}
    before_fp, before_texts = _load_answer_texts(data_dir, before)
    after_fp, after_texts = _load_answer_texts(data_dir, after)
    for variant, fp, expected_key, variant_key in (
        (before, before_fp, "before_fingerprint", "before_variant"),
        (after, after_fp, "after_fingerprint", "after_variant"),
    ):
        expected_variant = grade_prov.get(variant_key)
        if expected_variant is not None and expected_variant != variant:
            raise ValueError(
                f"Answer variant {variant!r} does not match grades provenance "
                f"({expected_variant!r})"
            )
        expected_fp = grade_prov.get(expected_key)
        if expected_fp != fp:
            raise ValueError(
                f"Answer log for {variant!r} does not match grades provenance "
                f"(expected {expected_fp!r}, got {fp!r})"
            )
    answer_texts = {before: before_texts, after: after_texts}
    picked = _select_stratified(grade_rows, count, seed)
    meta_path = data_dir / "labels.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "grades_fingerprint": fingerprint,
                "exported_ids": [r["answer_id"] for r in picked],
            },
            indent=2,
        )
    )
    with labels_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_LABEL_FIELDS)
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
    return labels_path


def _parse_bool(raw: str | None, column: str, answer_id: str) -> bool:
    cleaned = (raw or "").strip().lower()
    if cleaned in _TRUE_VALUES:
        return True
    if cleaned in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid {column} value {raw!r} for answer_id {answer_id}")


def cohens_kappa(pairs: list[tuple[bool, bool]]) -> float:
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


def _read_expected_ids(meta_path: Path, fingerprint: str) -> set[str]:
    if not meta_path.exists():
        raise ValueError("labels.meta.json not found; export labels first")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        exported = meta["exported_ids"]
        if not isinstance(exported, list) or any(not isinstance(x, str) for x in exported):
            raise ValueError("Invalid exported_ids in labels.meta.json")
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Unreadable labels.meta.json: {exc}") from exc
    if meta.get("grades_fingerprint") != fingerprint:
        raise ValueError("labels.meta.json belongs to a different grades log")
    return set(exported)


def compute_agreement(
    before: str,
    after: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Path:
    labels_path = data_dir / "labels.csv"
    if not labels_path.exists():
        raise ValueError(f"labels.csv not found in {data_dir}")
    fingerprint, judge_model, _, all_grades = _load_finished_grades(data_dir, before, after)
    expected_ids = _read_expected_ids(data_dir / "labels.meta.json", fingerprint)
    grades_by_id = {
        row["answer_id"]: row
        for row in all_grades
        if not row["failed"] and row["grade"] is not None
    }
    correct_pairs: list[tuple[bool, bool]] = []
    declined_pairs: list[tuple[bool, bool]] = []
    seen_ids: set[str] = set()
    with labels_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            aid = (row.get("answer_id") or "").strip()
            if aid in seen_ids:
                raise ValueError(f"Duplicate answer_id in labels.csv: {aid}")
            seen_ids.add(aid)
            if aid not in grades_by_id:
                raise ValueError(f"Unknown or failed answer_id in labels.csv: {aid}")
            judge_grade = grades_by_id[aid]["grade"]
            h_correct = _parse_bool(row.get("human_correct"), "human_correct", aid)
            h_declined = _parse_bool(row.get("human_declined"), "human_declined", aid)
            correct_pairs.append((bool(judge_grade["correct"]), h_correct))
            declined_pairs.append((bool(judge_grade["declined"]), h_declined))
    if not seen_ids or seen_ids != expected_ids:
        raise ValueError("labels.csv answer IDs do not match the exported set")

    summary = {
        "status": "complete",
        "grades_fingerprint": fingerprint,
        "judge_model": judge_model,
        "count": len(correct_pairs),
        "correct": {
            "agreement_rate": sum(1 for a, b in correct_pairs if a == b) / len(correct_pairs),
            "cohens_kappa": cohens_kappa(correct_pairs),
        },
        "declined": {
            "agreement_rate": sum(1 for a, b in declined_pairs if a == b) / len(declined_pairs),
            "cohens_kappa": cohens_kappa(declined_pairs),
        },
    }
    return results.write_summary(
        results.RESULTS_DIR / f"{before}-vs-{after}-agreement.json", summary
    )
