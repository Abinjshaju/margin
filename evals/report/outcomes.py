"""Build held-out answer, blinded grade, and human agreement payloads."""

from typing import Any

from evals.report import inputs as report_inputs
from evals.report import pricing
from evals.report import tuning as report_tuning
from evals.report.schemas import AnswerSummary, GradesSummary


def _answer_entry(fname: str, data: Any) -> dict[str, Any]:
    if not isinstance(data, AnswerSummary):
        return {"status": "not measured yet", "name": fname}
    tok = data.tokens
    prov = data.provenance
    models = prov.models
    model_name = models.chat or models.answer or "unknown"
    # Older answer logs and summaries without the passages setting used the fixed value of 5.
    passages = prov.settings.passages if prov.settings.passages is not None else 5
    cost = pricing.equivalent_paid_cost(
        tok.total_prompt_tokens, tok.total_completion_tokens, "answer"
    )
    return {
        "status": "complete",
        "name": fname,
        "split": prov.settings.split,
        "chunking": prov.settings.chunking,
        "tokenizer": prov.settings.tokenizer,
        "commit": prov.commit,
        "model": model_name,
        "passages": passages,
        "question_count": data.question_count,
        "failed_count": data.failed_count,
        "mean_passage_chars": data.mean_passage_chars,
        "tokens": tok.model_dump(),
        "citations": data.citations.model_dump() if data.citations is not None else None,
        "timing": data.timing.model_dump() if data.timing is not None else None,
        "equivalent_paid_cost_usd": cost,
        "equivalent_paid_cost_display": pricing.format_equivalent_cost(cost),
    }


def build_answers_payload(inputs: report_inputs.ReportInputs) -> dict[str, Any]:
    """Build held-out answer token, timing, citation, and cost payloads."""
    answers: dict[str, Any] = {
        "baseline": _answer_entry("baseline-answers", inputs.summaries.get("baseline-answers")),
        "final": _answer_entry("final-answers", inputs.summaries.get("final-answers")),
    }
    if inputs.first_build is not None:
        answers["final_p5"] = _answer_entry(
            "first-build/final-answers", inputs.first_build.summaries.get("final-answers")
        )
    return answers


def build_tuning_answers_payload(inputs: report_inputs.ReportInputs) -> list[dict[str, Any]]:
    """Build tuning answer payloads for the three answered tuning setups."""
    return [
        _answer_entry(fname, inputs.summaries.get(fname))
        for fname in (
            "baseline-tuning-answers",
            "normalized-tuning-answers",
            "tokens384-normalized-p12-tuning-answers",
        )
    ]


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
        vals = getattr(raw_paired, metric)
        if vals is not None:
            diff, low, high = vals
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
        "paired_count": raw_paired.paired_count,
        "paired_differences": paired,
    }
