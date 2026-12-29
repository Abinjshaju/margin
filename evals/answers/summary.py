"""Aggregate held-out answer logs into summaries without document or answer text."""

from collections import defaultdict
from statistics import fmean, quantiles
from typing import Any

from evals import results


def summarize_answers(log: results.RunLog) -> dict[str, Any]:
    rows = [row for row in log.rows if row["kind"] == "answer"]
    times = [row["seconds"] for row in rows]
    pcts = quantiles(times, n=100, method="inclusive") if len(times) > 1 else [times[0]] * 99
    valid_total = sum(len(row["valid_citations"]) for row in rows)
    expected_total = sum(sum(1 for hit in row["cited_expected"] if hit) for row in rows)
    by_type: dict[str, int] = defaultdict(int)
    for row in rows:
        by_type[row["type"]] += 1
    settings = log.identity.get("settings") or {}
    summary: dict[str, Any] = {
        "status": log.status,
        "provenance": log.identity,
        "question_count": len(rows),
        "failed_count": sum(1 for row in rows if row["failed"]),
        "mean_passage_chars": fmean(
            sum(len(chunk["text"]) for chunk in row["retrieved_chunks"]) for row in rows
        ),
        "by_type": dict(sorted(by_type.items())),
        "tokens": {
            "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "total_completion_tokens": sum(row["completion_tokens"] for row in rows),
            "mean_prompt_tokens": fmean(row["prompt_tokens"] for row in rows),
            "mean_completion_tokens": fmean(row["completion_tokens"] for row in rows),
        },
        "timing": {
            "total_seconds": sum(times),
            "mean_seconds": fmean(times),
            "p50_seconds": pcts[49],
            "p95_seconds": pcts[94],
        },
        "citations": {
            "answers_with_citations": sum(1 for row in rows if row["valid_citations"]),
            "total_valid_citations": valid_total,
            "total_invalid_citations": sum(len(row["invalid_citations"]) for row in rows),
            "expected_citations": expected_total,
            "expected_citation_rate": expected_total / valid_total if valid_total else 0.0,
        },
    }
    if settings.get("steps"):
        summary["plan_failures"] = sum(
            1 for row in log.rows if row["kind"] == "retrieval" and row.get("plan_failed")
        )
    return summary
