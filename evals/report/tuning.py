"""Build tuning, interval, and rebuild-variance payloads for the Stage 1 report."""

from typing import Any

from evals.metrics import RETRIEVAL_METRICS
from evals.report import expected_files
from evals.report import inputs as report_inputs
from evals.report.schemas import CompareSummary, IntervalMetrics, SearchSummary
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


def interval_dict(raw: IntervalMetrics, rebuild_diff: float | None = None) -> dict[str, Any]:
    return {
        "mean_diff": raw.mean_diff,
        "ci_low": raw.ci_low,
        "ci_high": raw.ci_high,
        "interpretation": interpret_with_rebuild(
            raw.mean_diff, raw.ci_low, raw.ci_high, rebuild_diff
        ),
    }


def search_row(
    name: str,
    summary: SearchSummary,
    *,
    kept: bool = False,
    comparison: CompareSummary | None = None,
    rebuild_diffs: dict[str, float] | None = None,
) -> dict[str, Any]:
    settings = summary.provenance.settings
    hr = summary.setups.hybrid_rerank
    by_type = {
        qtype: {
            "question_count": group.question_count,
            "means": group.means.as_dict(),
        }
        for qtype, group in sorted(hr.by_type.items())
    }
    comp_metrics: dict[str, Any] | None = None
    if comparison is not None:
        hr_comp = comparison.setups.hybrid_rerank.metrics
        comp_metrics = {
            m: interval_dict(hr_comp[m], (rebuild_diffs or {}).get(m)) for m in RETRIEVAL_METRICS
        }
        if "passage_recall@5" in hr_comp:
            comp_metrics["passage_recall@5"] = interval_dict(
                hr_comp["passage_recall@5"], (rebuild_diffs or {}).get("passage_recall@5")
            )
    return {
        "status": "complete",
        "name": name,
        "commit": summary.provenance.commit,
        "split": settings.split,
        "chunking": settings.chunking,
        "tokenizer": settings.tokenizer,
        "kept": kept,
        "question_count": summary.question_count,
        "means": hr.means.as_dict(),
        "by_type": by_type,
        "comparison": comp_metrics,
    }


def _same_search_settings(a: SearchSummary, b: SearchSummary) -> bool:
    sa, sb = a.provenance.settings, b.provenance.settings
    return bool(sa.chunking == sb.chunking and sa.tokenizer == sb.tokenizer)


def _pair_rebuild_entry(
    ref_label: str,
    ref_summary: SearchSummary,
    reb_label: str,
    reb_summary: SearchSummary,
) -> tuple[dict[str, Any], dict[str, float]]:
    bm = ref_summary.setups.hybrid_rerank.means.as_dict()
    om = reb_summary.setups.hybrid_rerank.means.as_dict()
    diffs = {m: abs(om[m] - bm[m]) for m in RETRIEVAL_METRICS}
    entry = {
        "reference": search_row(ref_label, ref_summary),
        "rebuilt": search_row(reb_label, reb_summary),
        "abs_diffs": diffs,
    }
    return entry, diffs


def build_rebuild_variance(
    inputs: report_inputs.ReportInputs,
) -> tuple[dict[str, Any] | None, dict[str, float], dict[str, float]]:
    """Extract Chroma index rebuild variance across builds for tuning and held-out."""
    first = inputs.first_build
    if first is not None:
        tuning_entry: dict[str, Any] | None = None
        heldout_entry: dict[str, Any] | None = None
        tuning_diffs: dict[str, float] = {}
        heldout_diffs: dict[str, float] = {}

        f_tun = first.summaries.get("baseline-tuning")
        s_tun = inputs.summaries.get("baseline-tuning")
        if isinstance(f_tun, SearchSummary) and isinstance(s_tun, SearchSummary):
            tuning_entry, tuning_diffs = _pair_rebuild_entry(
                "first-build/baseline-tuning", f_tun, "second-build/baseline-tuning", s_tun
            )

        f_held = first.summaries.get("baseline-heldout")
        s_held = inputs.summaries.get("baseline-heldout")
        if isinstance(f_held, SearchSummary) and isinstance(s_held, SearchSummary):
            heldout_entry, heldout_diffs = _pair_rebuild_entry(
                "first-build/baseline-heldout", f_held, "second-build/baseline-heldout", s_held
            )

        if tuning_entry is None and heldout_entry is None:
            return None, {}, {}
        return (
            {
                "tuning": tuning_entry,
                "heldout": heldout_entry,
                "abs_diffs": tuning_diffs,
            },
            tuning_diffs,
            heldout_diffs,
        )

    base = inputs.summaries.get("baseline-tuning")
    if not isinstance(base, SearchSummary):
        return None, {}, {}
    for spec in expected_files.TUNING_SPECS:
        if spec.name == "baseline-tuning":
            continue
        other = inputs.summaries.get(spec.name)
        if isinstance(other, SearchSummary) and _same_search_settings(base, other):
            entry, diffs = _pair_rebuild_entry("baseline-tuning", base, spec.name, other)
            entry["comparison_present"] = (
                inputs.comparisons.get("baseline-vs-baseline-cached-tuning") is not None
            )
            return entry, diffs, {}
    return None, {}, {}


def build_tuning_rows(
    inputs: report_inputs.ReportInputs, rebuild_diffs: dict[str, float]
) -> list[dict[str, Any]]:
    """Build tuning rows (or explicit not-measured-yet placeholders) excluding rebuild controls."""
    app_default = RetrievalConfig.app_default()
    baseline_data = inputs.summaries.get("baseline-tuning")
    rows: list[dict[str, Any]] = []
    for spec in expected_files.TUNING_SPECS:
        data = inputs.summaries.get(spec.name)
        is_rebuild_control = (
            spec.name != "baseline-tuning"
            and spec.chunking == "chars-4000"
            and spec.tokenizer == "whitespace"
        )
        if (
            isinstance(data, SearchSummary)
            and spec.name != "baseline-tuning"
            and isinstance(baseline_data, SearchSummary)
            and _same_search_settings(baseline_data, data)
        ):
            continue
        if data is None and is_rebuild_control:
            continue

        is_kept = (
            spec.name != "baseline-tuning"
            and spec.chunking == app_default.chunking
            and spec.tokenizer == app_default.tokenizer
        )
        if not isinstance(data, SearchSummary):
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
