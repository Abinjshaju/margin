"""Build held-out, speed, and top-level summary payloads for the Stage 1 report."""

from typing import Any

from evals.metrics import RETRIEVAL_METRICS
from evals.report import expected_files
from evals.report import inputs as report_inputs
from evals.report import tuning as report_tuning
from evals.report.schemas import MachineInfo, SearchSummary
from margin.services.search.config import RetrievalConfig

# Commits made before the in-memory BM25 cache existed rebuilt the keyword index per query.
KEYWORD_INDEX_REUSED_BY_COMMIT: dict[str, bool] = {
    "e1162eefda1459ed2db0daf9614d266e8fd5daeb": False,
    "7a5c7412735d51e10b651efdb261117e8e513113": True,
}


def _keyword_index_reused(commit: str | None) -> bool | None:
    if commit in KEYWORD_INDEX_REUSED_BY_COMMIT:
        return KEYWORD_INDEX_REUSED_BY_COMMIT[commit]
    return None


def _format_machine(machine: MachineInfo | None) -> str:
    if machine is None:
        return "unknown"
    chip = machine.chip or "unknown"
    mem_bytes = machine.memory_bytes
    if isinstance(mem_bytes, (int, float)) and mem_bytes > 0:
        return f"{chip} ({round(mem_bytes / (1024**3))} GB)"
    return chip


def build_heldout_payload(
    inputs: report_inputs.ReportInputs, rebuild_diffs: dict[str, float]
) -> dict[str, Any]:
    """Build held-out baseline, final, and paired-comparison payloads."""
    heldout: dict[str, Any] = {}
    for key, fname in (("baseline", "baseline-heldout"), ("final", "final-heldout")):
        data = inputs.summaries.get(fname)
        heldout[key] = (
            report_tuning.search_row(fname, data)
            if isinstance(data, SearchSummary)
            else {"status": "not measured yet", "name": fname}
        )

    heldout_comp = inputs.comparisons.get("baseline-vs-final-heldout")
    if heldout_comp is None:
        heldout["paired_comparison"] = {"status": "not measured yet"}
    else:
        hr_metrics = heldout_comp.setups.hybrid_rerank.metrics
        paired_metrics = {
            m: report_tuning.interval_dict(hr_metrics[m], rebuild_diffs.get(m))
            for m in RETRIEVAL_METRICS
        }
        if "passage_recall@5" in hr_metrics:
            paired_metrics["passage_recall@5"] = report_tuning.interval_dict(
                hr_metrics["passage_recall@5"], rebuild_diffs.get("passage_recall@5")
            )
        heldout["paired_comparison"] = {
            "status": "complete",
            "metrics": paired_metrics,
        }
    return heldout


def build_speed_rows(inputs: report_inputs.ReportInputs) -> list[dict[str, Any]]:
    """Build per-stage latency rows (or not-measured-yet rows) with BM25 reuse flags."""
    rows: list[dict[str, Any]] = []
    for name in (*expected_files.TUNING_VARIANTS, "baseline-heldout", "final-heldout"):
        spec = expected_files.SPECS_BY_NAME[name]
        data = inputs.summaries.get(name)
        if not isinstance(data, SearchSummary):
            rows.append(
                {
                    "status": "not measured yet",
                    "name": name,
                    "split": spec.split,
                    "commit": None,
                    "chunking": spec.chunking,
                    "tokenizer": spec.tokenizer,
                    "machine": "not measured yet",
                    "keyword_index_reused": None,
                    "stages_ms": {},
                }
            )
            continue
        prov = data.provenance
        rows.append(
            {
                "status": "complete",
                "name": name,
                "split": prov.settings.split,
                "commit": prov.commit,
                "chunking": prov.settings.chunking,
                "tokenizer": prov.settings.tokenizer,
                "machine": _format_machine(prov.machine),
                "keyword_index_reused": _keyword_index_reused(prov.commit),
                "stages_ms": {
                    stage: {"p50": lat.p50, "p95": lat.p95}
                    for stage, lat in data.speed.stages_ms.items()
                },
            }
        )
    return rows


def _build_speed_summary(speed_rows: list[dict[str, Any]], kept_rows: list[dict[str, Any]]) -> str:
    tuning_speed = {
        r["name"]: r for r in speed_rows if r["split"] == "tuning" and r.get("status") == "complete"
    }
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


def build_summary_payload(
    tuning: list[dict[str, Any]],
    heldout: dict[str, Any],
    speed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the plain-language top summary from RetrievalConfig.app_default() and results."""
    app_default = RetrievalConfig.app_default()
    kept_label = f"{app_default.chunking} + {app_default.tokenizer}"
    kept_rows = [r for r in tuning if r.get("kept") and r.get("status") == "complete"]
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

    tested_changes = [
        r for r in tuning if r["name"] != "baseline-tuning" and r.get("status") == "complete"
    ]
    return {
        "tested_tuning_count": len(tested_changes),
        "kept_config": kept_label,
        "heldout_status": heldout_status,
        "speed_summary": _build_speed_summary(speed_rows, kept_rows),
    }
