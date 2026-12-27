"""Build the structured JSON payload for the Stage 1 evaluation report."""

from typing import Any

from evals import pricing, report_inputs
from evals.metrics import RETRIEVAL_METRICS
from margin.services.search.config import RetrievalConfig

SAMPLE_CAVEAT = (
    "These results use 20,000 sampled documents from EnterpriseRAG-Bench, which is easier "
    "than the full 500,000-document corpus; scores are not comparable with the public leaderboard."
)
SELECTION_RULE = (
    "Candidates were chosen on tuning questions by the higher full-search (`hybrid-rerank`) "
    "nDCG@10, and kept only if they beat the baseline while Recall@5 fell by no more than 0.01. "
    "When a kept change's 95% confidence interval includes zero, that is stated plainly."
)

# Commits made before the in-memory BM25 cache existed rebuilt the keyword index per query.
KEYWORD_INDEX_REUSED_BY_COMMIT: dict[str, bool] = {
    "e1162eefda1459ed2db0daf9614d266e8fd5daeb": False,
    "7a5c7412735d51e10b651efdb261117e8e513113": True,
}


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


def _interpret_with_rebuild(
    diff: float,
    ci_low: float,
    ci_high: float,
    rebuild_diff: float | None,
) -> str:
    if rebuild_diff is not None and abs(diff) <= rebuild_diff:
        return "within rebuild variation"
    return describe_interval(diff, ci_low, ci_high)


def _keyword_index_reused(commit: str | None) -> bool | None:
    if commit in KEYWORD_INDEX_REUSED_BY_COMMIT:
        return KEYWORD_INDEX_REUSED_BY_COMMIT[commit]
    return None


def _format_machine(machine: dict[str, Any] | None) -> str:
    if not machine:
        return "unknown"
    chip = str(machine.get("chip") or "unknown")
    mem_bytes = machine.get("memory_bytes")
    if isinstance(mem_bytes, (int, float)) and mem_bytes > 0:
        return f"{chip} ({round(mem_bytes / (1024**3))} GB)"
    return chip


def _interval_dict(raw: dict[str, float], rebuild_diff: float | None = None) -> dict[str, Any]:
    diff, low, high = float(raw["mean_diff"]), float(raw["ci_low"]), float(raw["ci_high"])
    return {
        "mean_diff": diff,
        "ci_low": low,
        "ci_high": high,
        "interpretation": _interpret_with_rebuild(diff, low, high, rebuild_diff),
    }


def _search_row(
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
            m: _interval_dict(hr_comp[m], (rebuild_diffs or {}).get(m)) for m in RETRIEVAL_METRICS
        }
    return {
        "name": name,
        "commit": summary["provenance"].get("commit"),
        "split": settings["split"],
        "chunking": settings["chunking"],
        "tokenizer": settings["tokenizer"],
        "kept": kept,
        "question_count": summary["question_count"],
        "means": {m: hr["means"][m] for m in RETRIEVAL_METRICS},
        "by_type": by_type,
        "comparison": comp_metrics,
    }


def _build_speed_rows(inputs: report_inputs.ReportInputs) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in (*report_inputs.TUNING_VARIANTS, "baseline-heldout", "final-heldout"):
        data = inputs.summaries.get(name)
        if data is None:
            continue
        prov = data["provenance"]
        speed = data.get("speed") or {}
        rows.append(
            {
                "name": name,
                "split": prov["settings"]["split"],
                "commit": prov.get("commit"),
                "chunking": prov["settings"]["chunking"],
                "tokenizer": prov["settings"]["tokenizer"],
                "machine": _format_machine(prov.get("machine")),
                "keyword_index_reused": _keyword_index_reused(prov.get("commit")),
                "stages_ms": speed.get("stages_ms") or {},
            }
        )
    return rows


def _build_grades_payload(raw: dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        return {"status": "not measured yet"}
    paired: dict[str, Any] = {}
    raw_paired = raw.get("paired_differences") or {}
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
                "interpretation": describe_interval(
                    diff, low, high, higher_is_better=higher_is_better
                ),
            }
    return {
        "status": "complete",
        "variants": raw.get("variants") or {},
        "paired_count": raw_paired.get("paired_count"),
        "paired_differences": paired,
    }


def _same_search_settings(a: dict[str, Any], b: dict[str, Any]) -> bool:
    sa, sb = a["provenance"]["settings"], b["provenance"]["settings"]
    return bool(sa["chunking"] == sb["chunking"] and sa["tokenizer"] == sb["tokenizer"])


def _build_speed_summary(speed_rows: list[dict[str, Any]], kept_rows: list[dict[str, Any]]) -> str:
    tuning_speed = {r["name"]: r for r in speed_rows if r["split"] == "tuning"}
    base = tuning_speed.get("baseline-tuning")
    if base is None:
        return "Speed comparison across keyword-index reuse is not available."
    b_p50 = base["stages_ms"].get("total", {}).get("p50")
    if not isinstance(b_p50, (int, float)):
        return "Speed comparison across keyword-index reuse is not available."

    same_reused = [
        r
        for r in tuning_speed.values()
        if r["name"] != "baseline-tuning"
        and r["keyword_index_reused"] is True
        and r["chunking"] == base["chunking"]
        and r["tokenizer"] == base["tokenizer"]
    ]
    parts: list[str] = []
    if same_reused:
        s_p50 = same_reused[0]["stages_ms"].get("total", {}).get("p50")
        if isinstance(s_p50, (int, float)):
            parts.append(
                f"With identical settings ({base['chunking']}, {base['tokenizer']}), reusing the "
                f"in-memory BM25 keyword index reduced tuning P50 total latency from "
                f"{b_p50:.1f} ms ({base['name']}) to {s_p50:.1f} ms ({same_reused[0]['name']})"
            )
    if kept_rows:
        kept_speed = tuning_speed.get(kept_rows[0]["name"])
        if kept_speed and kept_speed["keyword_index_reused"] is True:
            k_p50 = kept_speed["stages_ms"].get("total", {}).get("p50")
            if isinstance(k_p50, (int, float)):
                parts.append(
                    f"with the kept settings ({kept_speed['chunking']}, "
                    f"{kept_speed['tokenizer']}), P50 total latency is {k_p50:.1f} ms "
                    f"({kept_speed['name']})"
                )
    return "; ".join(parts) + "." if parts else "Speed comparison is not available."


def _build_summary(
    tuning: list[dict[str, Any]],
    heldout: dict[str, Any],
    speed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    kept_rows = [r for r in tuning if r["kept"]]
    kept_label = (
        f"{kept_rows[0]['chunking']} + {kept_rows[0]['tokenizer']}" if kept_rows else "none"
    )
    paired = heldout["paired_comparison"]
    if heldout["final"].get("status") == "not measured yet":
        heldout_status = "Held-out final results are not measured yet."
    elif paired.get("status") == "complete":
        ndcg = paired["metrics"]["ndcg@10"]
        heldout_status = (
            f"Held-out nDCG@10 changed by {ndcg['mean_diff']:+.4f} "
            f"[{ndcg['ci_low']:+.4f}, {ndcg['ci_high']:+.4f}] ({ndcg['interpretation']})."
        )
    else:
        heldout_status = "Held-out paired comparison is not measured yet."

    tested_changes = [r for r in tuning if r["name"] != "baseline-tuning"]
    return {
        "tested_tuning_count": len(tested_changes),
        "kept_config": kept_label,
        "heldout_status": heldout_status,
        "speed_summary": _build_speed_summary(speed_rows, kept_rows),
    }


def _compute_rebuild_variance(
    inputs: report_inputs.ReportInputs,
) -> tuple[dict[str, Any] | None, dict[str, float]]:
    base = inputs.summaries.get("baseline-tuning")
    if base is None:
        return None, {}
    for name in report_inputs.TUNING_VARIANTS:
        if name == "baseline-tuning":
            continue
        other = inputs.summaries.get(name)
        if other is not None and _same_search_settings(base, other):
            bm = base["setups"]["hybrid-rerank"]["means"]
            om = other["setups"]["hybrid-rerank"]["means"]
            diffs = {m: abs(float(om[m]) - float(bm[m])) for m in RETRIEVAL_METRICS}
            payload = {
                "reference": _search_row("baseline-tuning", base),
                "rebuilt": _search_row(name, other),
                "abs_diffs": diffs,
            }
            return payload, diffs
    return None, {}


def build_report_payload(inputs: report_inputs.ReportInputs) -> dict[str, Any]:
    """Assemble the complete deterministic report payload from validated inputs."""
    app_default = RetrievalConfig.app_default()
    rebuild_payload, rebuild_diffs = _compute_rebuild_variance(inputs)
    baseline_data = inputs.summaries.get("baseline-tuning")

    tuning: list[dict[str, Any]] = []
    for name in report_inputs.TUNING_VARIANTS:
        data = inputs.summaries.get(name)
        if data is None:
            continue
        # Equal-settings rebuild runs measure index variance, not a candidate change.
        if (
            name != "baseline-tuning"
            and baseline_data is not None
            and _same_search_settings(baseline_data, data)
        ):
            continue
        settings = data["provenance"]["settings"]
        is_kept = (
            name != "baseline-tuning"
            and settings["chunking"] == app_default.chunking
            and settings["tokenizer"] == app_default.tokenizer
        )
        comp = inputs.comparisons.get(f"baseline-vs-{name}")
        tuning.append(
            _search_row(name, data, kept=is_kept, comparison=comp, rebuild_diffs=rebuild_diffs)
        )

    heldout: dict[str, Any] = {}
    for key, fname in (("baseline", "baseline-heldout"), ("final", "final-heldout")):
        data = inputs.summaries.get(fname)
        heldout[key] = (
            _search_row(fname, data) if data is not None else {"status": "not measured yet"}
        )

    heldout_comp = inputs.comparisons.get("baseline-vs-final-heldout")
    if heldout_comp is None:
        heldout["paired_comparison"] = {"status": "not measured yet"}
    else:
        hr_metrics = heldout_comp["setups"]["hybrid-rerank"]["metrics"]
        heldout["paired_comparison"] = {
            "status": "complete",
            "metrics": {
                m: _interval_dict(hr_metrics[m], rebuild_diffs.get(m)) for m in RETRIEVAL_METRICS
            },
        }

    answers: dict[str, Any] = {}
    for key, fname in (("baseline", "baseline-answers"), ("final", "final-answers")):
        data = inputs.summaries.get(fname)
        if data is None:
            answers[key] = {"status": "not measured yet"}
        else:
            tok = data["tokens"]
            cost = pricing.equivalent_paid_cost(
                tok["total_prompt_tokens"], tok["total_completion_tokens"], "answer"
            )
            answers[key] = {
                "status": "complete",
                "question_count": data["question_count"],
                "tokens": tok,
                "equivalent_paid_cost_usd": cost,
                "equivalent_paid_cost_display": pricing.format_equivalent_cost(cost),
            }

    speed_rows = _build_speed_rows(inputs)
    agreement_data = inputs.summaries.get("baseline-vs-final-agreement")
    return {
        "caveat": SAMPLE_CAVEAT,
        "selection_rule": SELECTION_RULE,
        "summary": _build_summary(tuning, heldout, speed_rows),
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
        "answers": answers,
        "grades": _build_grades_payload(inputs.summaries.get("baseline-vs-final-grades")),
        "agreement": agreement_data
        if agreement_data is not None
        else {"status": "not measured yet"},
    }
