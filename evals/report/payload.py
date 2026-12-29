"""Assemble the complete deterministic report payload from validated inputs."""

from typing import Any

from evals.report import heldout as report_heldout
from evals.report import inputs as report_inputs
from evals.report import outcomes as report_outcomes
from evals.report import pricing
from evals.report import tuning as report_tuning
from evals.report.schemas import AgreementSummary

SAMPLE_CAVEAT = (
    "These results use 20,000 sampled documents from EnterpriseRAG-Bench, which is easier "
    "than the full 500,000-document corpus; scores are not comparable with the public leaderboard."
)
_SELECTION_RULE_BASE = (
    "1) First index build: tuning and held-out searches ran, plus 100 held-out answers for "
    "baseline and `tokens-384 + normalized` (5 passages). The search rule was set first: "
    "choose tuning candidates by higher full-search (`hybrid-rerank`) nDCG@10 with Recall@5 "
    "not falling by more than 0.01. "
    "2) A private early read of those first held-out answers showed the 5-passage short "
    "chunks did worse, so held-out questions had been looked at once. "
    "3) Three setups were then answered on 100 tuning questions (`baseline`, `normalized`, and "
    "`tokens-384 + normalized` with 12 passages); a private judge (Codex) chose "
    "`tokens-384 + normalized` with 12 passages on tuning. "
    "4) Before running it on held-out questions, an answer rule was added: keep a candidate "
    "only if it gets at least as many held-out answers right as the baseline with completeness "
    "not clearly lower. It did not pass in our internal check, so the baseline settings "
    "(`chars-4000`, `whitespace`) remained the default at the end of Stage 1 (the original "
    "pipeline); {grade_status}. "
    "5) Second index build: every search run was repeated with the five-passage score "
    "(`passage_recall@5`)."
)
SELECTION_RULE = _SELECTION_RULE_BASE.format(grade_status="public grades are pending")


def _selection_rule(grades_payload: dict[str, Any]) -> str:
    grade_status = (
        "public grades are reported below"
        if grades_payload.get("status") == "complete"
        else "public grades are pending"
    )
    return _SELECTION_RULE_BASE.format(grade_status=grade_status)


def build_report_payload(inputs: report_inputs.ReportInputs) -> dict[str, Any]:
    """Assemble the complete deterministic report payload from validated inputs."""
    rebuild_payload, tuning_rebuild_diffs, heldout_rebuild_diffs = (
        report_tuning.build_rebuild_variance(inputs)
    )
    tuning = report_tuning.build_tuning_rows(inputs, tuning_rebuild_diffs)
    heldout = report_heldout.build_heldout_payload(inputs, heldout_rebuild_diffs)
    speed_rows = report_heldout.build_speed_rows(inputs)
    grades_payload = report_outcomes.build_grades_payload(
        inputs.summaries.get("baseline-vs-final-grades")
    )
    agreement_data = inputs.summaries.get("baseline-vs-final-agreement")

    return {
        "caveat": SAMPLE_CAVEAT,
        "selection_rule": _selection_rule(grades_payload),
        "summary": report_heldout.build_summary_payload(
            tuning, heldout, speed_rows, grades=grades_payload
        ),
        "repeated_ids": inputs.manifest.get("repeated_ids", []),
        "pricing": {
            "date": pricing.PRICE_TABLE_DATE,
            "rates_usd_per_1m": pricing.EQUIVALENT_PRICES_USD_PER_1M,
        },
        "tuning": tuning,
        "rebuild_variance": rebuild_payload,
        "heldout": heldout,
        "speed": speed_rows,
        "answers": report_outcomes.build_answers_payload(inputs),
        "tuning_answers": report_outcomes.build_tuning_answers_payload(inputs),
        "grades": grades_payload,
        "agreement": (
            agreement_data.model_dump()
            if isinstance(agreement_data, AgreementSummary)
            else {"status": "not measured yet"}
        ),
    }
