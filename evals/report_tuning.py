"""Build tuning, interval, and rebuild-variance payloads for the Stage 1 report."""

from typing import Any

from evals import report_inputs
from evals.metrics import RETRIEVAL_METRICS
from margin.services.search.config import RetrievalConfig


def describe_interval(
    diff: float, ci_low: float, ci_high: float, *, higher_is_better: bool = True
) -> str:
    """Apply the report wording rule to a paired 95% confidence interval."""
    if ci_low <= 0.0 <= ci_high:
        worse = diff < 0 if higher_is_better else diff > 0
        return "no clear change" if worse else "no clear improvement"
    if ci_high < 0.0:
        return "clear drop" if higher_is_better else "clear improvement"
    return "clear improvement" if higher_is_better else "clear regression"


def interpret_with_rebuild(
    diff: float,
    ci_low: float,
    ci_high: float,
    rebuild_diff: float | None,
) -> str:
    """Gate interval wording against measured Chroma index rebuild variation."""
    if rebuild_diff is not None and abs(diff) <= rebuild_diff:
        return "within rebuild variation"
    return describe_interval(diff, ci_low, ci_high)


def interval_dict(raw: dict[str, float], rebuild_diff: float | None = None) -> dict[str, Any]:
    diff, low, high = float(raw["mean_diff"]), float(raw["ci_low"]), float(raw["ci_high"])
    return {
        "mean_diff": diff,
        "ci_low": low,
        "ci_high": high,
        "interpretation": interpret_with_rebuild(diff, low, high, rebuild_diff),
    }


def search_row(
    name: str,
    summary: dict[str, Any],
    *,
    kept: bool = False,
    comparison: dict[str, Any] | None = None,
    rebuild_diffs: dict[str, float] | None = None,
) -> dict[str, Any]:
    settings = summary["provenance"]["settings"]
    hr = summary["setups"]["hybrid-rerank"]
    by_type = {
        qtype: {
            "question_count": group["question_count"],
            "means": {m: group["means"][m] for m in RETRIEVAL_METRICS},
        }
        for qtype, group in sorted((hr.get("by_type") or {}).items())
    }
    comp_metrics: dict[str, Any] | None = None
    if comparison is not None:
        hr_comp = comparison["setups"]["hybrid-rerank"]["metrics"]
        comp_metrics = {
            m: interval_dict(hr_comp[m], (rebuild_diffs or {}).get(m)) for m in RETRIEVAL_METRICS
        }
        if "passage_recall@5" in hr_comp:
            comp_metrics["passage_recall@5"] = interval_dict(
                hr_comp["passage_recall@5"], (rebuild_diffs or {}).get("passage_recall@5")
            )
    means: dict[str, float] = {m: hr["means"][m] for m in RETRIEVAL_METRICS}
    if isinstance(hr["means"].get("passage_recall@5"), (int, float)):
        means["passage_recall@5"] = float(hr["means"]["passage_recall@5"])
    return {
        "status": "complete",
        "name": name,
        "commit": summary["provenance"].get("commit"),
        "split": settings["split"],
        "chunking": settings["chunking"],
        "tokenizer": settings["tokenizer"],
        "kept": kept,
        "question_count": summary["question_count"],
        "means": means,
        "by_type": by_type,
        "comparison": comp_metrics,
    }


def _same_search_settings(a: dict[str, Any], b: dict[str, Any]) -> bool:
    sa, sb = a["provenance"]["settings"], b["provenance"]["settings"]
    return bool(sa["chunking"] == sb["chunking"] and sa["tokenizer"] == sb["tokenizer"])


def build_rebuild_variance(
    inputs: report_inputs.ReportInputs,
) -> tuple[dict[str, Any] | None, dict[str, float]]:
    """Extract Chroma index rebuild variance from equal-settings tuning runs."""
    base = inputs.summaries.get("baseline-tuning")
    if base is None:
        return None, {}
    for spec in report_inputs.TUNING_SPECS:
        if spec.name == "baseline-tuning":
            continue
        other = inputs.summaries.get(spec.name)
        if other is not None and _same_search_settings(base, other):
            bm = base["setups"]["hybrid-rerank"]["means"]
            om = other["setups"]["hybrid-rerank"]["means"]
            diffs = {m: abs(float(om[m]) - float(bm[m])) for m in RETRIEVAL_METRICS}
            payload = {
                "reference": search_row("baseline-tuning", base),
                "rebuilt": search_row(spec.name, other),
                "abs_diffs": diffs,
            }
            return payload, diffs
    return None, {}


def build_tuning_rows(
    inputs: report_inputs.ReportInputs, rebuild_diffs: dict[str, float]
) -> list[dict[str, Any]]:
    """Build tuning rows (or explicit not-measured-yet placeholders) excluding rebuild controls."""
    app_default = RetrievalConfig.app_default()
    baseline_data = inputs.summaries.get("baseline-tuning")
    rows: list[dict[str, Any]] = []
    for spec in report_inputs.TUNING_SPECS:
        data = inputs.summaries.get(spec.name)
        is_rebuild_control = (
            spec.name != "baseline-tuning"
            and spec.chunking == "chars-4000"
            and spec.tokenizer == "whitespace"
        )
        if data is not None and spec.name != "baseline-tuning" and baseline_data is not None:
            if _same_search_settings(baseline_data, data):
                continue
        elif data is None and is_rebuild_control:
            continue

        is_kept = (
            spec.name != "baseline-tuning"
            and spec.chunking == app_default.chunking
            and spec.tokenizer == app_default.tokenizer
        )
        if data is None:
            rows.append(
                {
                    "status": "not measured yet",
                    "name": spec.name,
                    "split": spec.split,
                    "chunking": spec.chunking,
                    "tokenizer": spec.tokenizer,
                    "kept": is_kept,
                    "comparison": None,
                }
            )
            continue
        comp = inputs.comparisons.get(f"baseline-vs-{spec.name}")
        rows.append(
            search_row(
                spec.name,
                data,
                kept=is_kept,
                comparison=comp,
                rebuild_diffs=rebuild_diffs,
            )
        )
    return rows
