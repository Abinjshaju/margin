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
SELECTION_RULE = (
    "Candidates were chosen on tuning questions by the higher full-search (`hybrid-rerank`) "
    "nDCG@10, and kept only if they beat the baseline while Recall@5 fell by no more than 0.01. "
    "When a kept change's 95% confidence interval includes zero, that is stated plainly."
)


def build_report_payload(inputs: report_inputs.ReportInputs) -> dict[str, Any]:
    """Assemble the complete deterministic report payload from validated inputs."""
    rebuild_payload, rebuild_diffs = report_tuning.build_rebuild_variance(inputs)
    tuning = report_tuning.build_tuning_rows(inputs, rebuild_diffs)
    heldout = report_heldout.build_heldout_payload(inputs, rebuild_diffs)
    speed_rows = report_heldout.build_speed_rows(inputs)
    agreement_data = inputs.summaries.get("baseline-vs-final-agreement")

    return {
        "caveat": SAMPLE_CAVEAT,
        "selection_rule": SELECTION_RULE,
        "summary": report_heldout.build_summary_payload(tuning, heldout, speed_rows),
        "repeated_ids": inputs.manifest.get("repeated_ids", []),
        "pricing": {
            "name": pricing.PRICE_TABLE_NAME,
            "source": pricing.PRICE_TABLE_SOURCE,
            "date": pricing.PRICE_TABLE_DATE,
            "rates_usd_per_1m": pricing.EQUIVALENT_PRICES_USD_PER_1M,
        },
        "tuning": tuning,
        "rebuild_variance": rebuild_payload,
        "heldout": heldout,
        "speed": speed_rows,
        "answers": report_outcomes.build_answers_payload(inputs),
        "grades": report_outcomes.build_grades_payload(
            inputs.summaries.get("baseline-vs-final-grades")
        ),
        "agreement": (
            agreement_data.model_dump()
            if isinstance(agreement_data, AgreementSummary)
            else {"status": "not measured yet"}
        ),
    }
