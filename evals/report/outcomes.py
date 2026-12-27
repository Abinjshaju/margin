"""Build held-out answer, blinded grade, and human agreement payloads."""

from typing import Any

from evals.report import inputs as report_inputs
from evals.report import pricing
from evals.report import tuning as report_tuning
from evals.report.schemas import AnswerSummary, GradesSummary


def build_answers_payload(inputs: report_inputs.ReportInputs) -> dict[str, Any]:
    """Build answer token and equivalent-cost payloads for baseline and final."""
    answers: dict[str, Any] = {}
    for key, fname in (("baseline", "baseline-answers"), ("final", "final-answers")):
        data = inputs.summaries.get(fname)
        if not isinstance(data, AnswerSummary):
            answers[key] = {"status": "not measured yet", "name": fname}
            continue
        tok = data.tokens
        models = data.provenance.models
        model_name = models.chat or models.answer or "unknown"
        cost = pricing.equivalent_paid_cost(
            tok.total_prompt_tokens, tok.total_completion_tokens, "answer"
        )
        answers[key] = {
            "status": "complete",
            "name": fname,
            "model": model_name,
            "question_count": data.question_count,
            "tokens": tok.model_dump(),
            "equivalent_paid_cost_usd": cost,
            "equivalent_paid_cost_display": pricing.format_equivalent_cost(cost),
        }
    return answers


def build_grades_payload(raw: Any) -> dict[str, Any]:
    """Build blinded judge grade stats and direction-aware paired differences."""
    if not isinstance(raw, GradesSummary):
        return {"status": "not measured yet"}
    paired: dict[str, Any] = {}
    raw_paired = raw.paired_differences
    for metric, higher_is_better in (
        ("correct", True),
        ("completeness", True),
        ("wrong_refusal", False),
    ):
        vals = raw_paired.get(metric)
        if isinstance(vals, list) and len(vals) == 3:
            diff, low, high = float(vals[0]), float(vals[1]), float(vals[2])
            paired[metric] = {
                "mean_diff": diff,
                "ci_low": low,
                "ci_high": high,
                "higher_is_better": higher_is_better,
                "interpretation": report_tuning.describe_interval(
                    diff, low, high, higher_is_better=higher_is_better
                ),
            }
    return {
        "status": "complete",
        "judge_model": raw.provenance.judge_model,
        "variants": {name: stats.model_dump() for name, stats in raw.variants.items()},
        "paired_count": raw_paired.get("paired_count"),
        "paired_differences": paired,
    }
