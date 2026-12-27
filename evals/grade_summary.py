"""Aggregate blinded grades and paired bootstrap comparisons without text."""

from collections import defaultdict
from statistics import fmean
from typing import Any

from evals.metrics import paired_bootstrap


def _variant_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [row for row in rows if not row["failed"] and row["grade"] is not None]
    completeness_vals = [
        row["grade"]["completeness"] for row in graded if row["grade"]["completeness"] is not None
    ]
    info_not_found = [row for row in graded if row["type"] == "info_not_found"]
    other = [row for row in graded if row["type"] != "info_not_found"]
    failed_rows = [row for row in rows if row["failed"]]
    return {
        "question_count": len(rows),
        "graded_count": len(graded),
        "failed_count": len(failed_rows),
        "failure_reasons": {
            reason: sum(1 for row in failed_rows if row.get("failure_reason") == reason)
            for reason in ("malformed", "too_large")
        },
        "correct_rate": fmean(1.0 if row["grade"]["correct"] else 0.0 for row in graded)
        if graded
        else 0.0,
        "mean_completeness": fmean(completeness_vals) if completeness_vals else None,
        "correct_refusals": sum(
            1 for row in info_not_found if row["grade"]["correct"] and row["grade"]["declined"]
        ),
        "correct_refusal_rate": (
            fmean(
                1.0 if (row["grade"]["correct"] and row["grade"]["declined"]) else 0.0
                for row in info_not_found
            )
            if info_not_found
            else None
        ),
        "wrong_refusals": sum(1 for row in other if row["grade"]["declined"]),
        "wrong_refusal_rate": (
            fmean(1.0 if row["grade"]["declined"] else 0.0 for row in other) if other else None
        ),
    }


def _paired_diffs(
    before_rows: list[dict[str, Any]], after_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    b_map = {
        row["question_id"]: row
        for row in before_rows
        if not row["failed"] and row["grade"] is not None
    }
    a_map = {
        row["question_id"]: row
        for row in after_rows
        if not row["failed"] and row["grade"] is not None
    }
    shared = sorted(b_map.keys() & a_map.keys())
    if not shared:
        return {}
    diffs: dict[str, Any] = {
        "paired_count": len(shared),
        "correct": list(
            paired_bootstrap(
                [1.0 if b_map[qid]["grade"]["correct"] else 0.0 for qid in shared],
                [1.0 if a_map[qid]["grade"]["correct"] else 0.0 for qid in shared],
            )
        ),
    }
    comp_ids = [
        qid
        for qid in shared
        if b_map[qid]["grade"]["completeness"] is not None
        and a_map[qid]["grade"]["completeness"] is not None
    ]
    if comp_ids:
        diffs["completeness"] = list(
            paired_bootstrap(
                [float(b_map[qid]["grade"]["completeness"]) for qid in comp_ids],
                [float(a_map[qid]["grade"]["completeness"]) for qid in comp_ids],
            )
        )
    other_ids = [qid for qid in shared if b_map[qid]["type"] != "info_not_found"]
    if other_ids:
        diffs["wrong_refusal"] = list(
            paired_bootstrap(
                [1.0 if b_map[qid]["grade"]["declined"] else 0.0 for qid in other_ids],
                [1.0 if a_map[qid]["grade"]["declined"] else 0.0 for qid in other_ids],
            )
        )
    return diffs


def summarize_grades(
    rows: list[dict[str, Any]],
    before: str,
    after: str,
    provenance: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    grade_rows = [row for row in rows if row["kind"] == "grade"]
    variants: dict[str, Any] = {}
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in grade_rows:
        by_variant[row["variant"]].append(row)
    for name in (before, after):
        v_rows = by_variant[name]
        kinds = sorted({row["type"] for row in v_rows})
        variants[name] = {
            **_variant_stats(v_rows),
            "by_type": {
                kind: _variant_stats([row for row in v_rows if row["type"] == kind])
                for kind in kinds
            },
        }
    return {
        "status": status,
        "provenance": provenance,
        "variants": variants,
        "paired_differences": _paired_diffs(by_variant[before], by_variant[after]),
    }
