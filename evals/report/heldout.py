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
    "c40d686ea9ff52236c83bf01aa4dbb3032a68616": True,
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


def _build_single_heldout(
    summaries: dict[str, Any],
    comparisons: dict[str, Any],
    rebuild_diffs: dict[str, float],
) -> dict[str, Any]:
    heldout: dict[str, Any] = {}
    for key, fname in (("baseline", "baseline-heldout"), ("final", "final-heldout")):
        data = summaries.get(fname)
        spec = expected_files.SPECS_BY_NAME[fname]
        heldout[key] = (
            report_tuning.search_row(fname, data)
            if isinstance(data, SearchSummary)
            else {
                "status": "not measured yet",
                "name": fname,
                "chunking": spec.chunking,
                "tokenizer": spec.tokenizer,
            }
        )

    heldout_comp = comparisons.get("baseline-vs-final-heldout")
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


def _setup_rows(summaries: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fname in ("baseline-heldout", "final-heldout"):
        data = summaries.get(fname)
        if not isinstance(data, SearchSummary):
            continue
        settings = data.provenance.settings
        for setup_name in ("keyword", "dense", "hybrid", "hybrid-rerank"):
            setup = getattr(data.setups, setup_name.replace("-", "_"))
            if setup is None:
                continue
            rows.append(
                {
                    "status": "complete",
                    "name": f"{fname} ({setup_name})",
                    "run": fname,
                    "setup": setup_name,
                    "chunking": settings.chunking,
                    "tokenizer": settings.tokenizer,
                    "question_count": setup.question_count,
                    "means": setup.means.as_dict(),
                }
            )
    return rows


def build_heldout_payload(
    inputs: report_inputs.ReportInputs, rebuild_diffs: dict[str, float]
) -> dict[str, Any]:
    """Build held-out baseline, final, and paired-comparison payloads for both builds."""
    heldout = _build_single_heldout(inputs.summaries, inputs.comparisons, rebuild_diffs)
    setup_rows = _setup_rows(inputs.summaries)
    if setup_rows:
        heldout["setup_rows"] = setup_rows
    if inputs.first_build is not None:
        first_heldout = _build_single_heldout(
            inputs.first_build.summaries, inputs.first_build.comparisons, rebuild_diffs
        )
        heldout["first_build"] = first_heldout
        p1 = first_heldout.get("paired_comparison", {})
        p2 = heldout.get("paired_comparison", {})
        if p1.get("status") == "complete" and p2.get("status") == "complete":
            m1, m2 = p1["metrics"], p2["metrics"]
            consistent = [
                m
                for m in RETRIEVAL_METRICS
                if m1[m]["interpretation"] == "clear improvement"
                and m2[m]["interpretation"] == "clear improvement"
            ]
            heldout["consistent_clear_improvements"] = consistent
            heldout["narrow_consistent_metrics"] = [
                m for m in consistent if m2[m]["ci_low"] < rebuild_diffs.get(m, 0.0)
            ]
            heldout["build1_only_clear"] = [
                m
                for m in RETRIEVAL_METRICS
                if m1[m]["interpretation"] == "clear improvement"
                and m2[m]["interpretation"] != "clear improvement"
            ]
            heldout["build2_only_clear"] = [
                m
                for m in RETRIEVAL_METRICS
                if m2[m]["interpretation"] == "clear improvement"
                and m1[m]["interpretation"] != "clear improvement"
            ]
    return heldout


def _speed_row(
    name: str, split: str | None, chunking: str | None, tokenizer: str | None, data: Any
) -> dict[str, Any]:
    if not isinstance(data, SearchSummary):
        return {
            "status": "not measured yet",
            "name": name,
            "split": split,
            "commit": None,
            "chunking": chunking,
            "tokenizer": tokenizer,
            "machine": "not measured yet",
            "keyword_index_reused": None,
            "stages_ms": {},
        }
    prov = data.provenance
    return {
        "status": "complete",
        "name": name,
        "split": prov.settings.split,
        "commit": prov.commit,
        "chunking": prov.settings.chunking,
        "tokenizer": prov.settings.tokenizer,
        "machine": _format_machine(prov.machine),
        "keyword_index_reused": _keyword_index_reused(prov.commit),
        "stages_ms": {
            stage: {"p50": lat.p50, "p95": lat.p95} for stage, lat in data.speed.stages_ms.items()
        },
    }


def build_speed_rows(inputs: report_inputs.ReportInputs) -> list[dict[str, Any]]:
    """Build per-stage latency rows (or not-measured-yet rows) with BM25 reuse flags."""
    rows: list[dict[str, Any]] = []
    for name in (*expected_files.TUNING_VARIANTS, "baseline-heldout", "final-heldout"):
        spec = expected_files.SPECS_BY_NAME[name]
        rows.append(
            _speed_row(name, spec.split, spec.chunking, spec.tokenizer, inputs.summaries.get(name))
        )
    if inputs.first_build is not None:
        for name in ("baseline-tuning", "baseline-cached-tuning"):
            spec = expected_files.SPECS_BY_NAME[name]
            rows.append(
                _speed_row(
                    f"first-build/{name}",
                    spec.split,
                    spec.chunking,
                    spec.tokenizer,
                    inputs.first_build.summaries.get(name),
                )
            )
    return rows


def _build_speed_summary(speed_rows: list[dict[str, Any]], kept_rows: list[dict[str, Any]]) -> str:
    tuning_speed = {
        r["name"]: r for r in speed_rows if r["split"] == "tuning" and r.get("status") == "complete"
    }
    no_reuse_base = next(
        (
            r
            for r in tuning_speed.values()
            if r["keyword_index_reused"] is False
            and r["chunking"] == "chars-4000"
            and r["tokenizer"] == "whitespace"
        ),
        None,
    )
    if no_reuse_base is None:
        return "Speed comparison across keyword-index reuse is not available."
    b_p50 = no_reuse_base["stages_ms"].get("total", {}).get("p50")
    if not isinstance(b_p50, (int, float)):
        return "Speed comparison across keyword-index reuse is not available."

    same_reused = [
        r
        for r in tuning_speed.values()
        if r["name"] != no_reuse_base["name"]
        and r["keyword_index_reused"] is True
        and r["chunking"] == no_reuse_base["chunking"]
        and r["tokenizer"] == no_reuse_base["tokenizer"]
    ]
    parts: list[str] = []
    if same_reused:
        reused_run = next(
            (r for r in same_reused if r["name"].endswith("baseline-cached-tuning")),
            same_reused[0],
        )
        s_p50 = reused_run["stages_ms"].get("total", {}).get("p50")
        if isinstance(s_p50, (int, float)):
            parts.append(
                f"With identical settings ({no_reuse_base['chunking']}, "
                f"{no_reuse_base['tokenizer']}), reusing the in-memory BM25 keyword index "
                f"reduced tuning P50 total latency from {b_p50:.1f} ms "
                f"({no_reuse_base['name']}) to {s_p50:.1f} ms ({reused_run['name']})"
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


def _format_two_build_heldout_status(heldout: dict[str, Any], grades: dict[str, Any] | None) -> str:
    consistent = heldout.get("consistent_clear_improvements") or []
    narrow = heldout.get("narrow_consistent_metrics") or []
    b1_only = heldout.get("build1_only_clear") or []
    b2_only = heldout.get("build2_only_clear") or []

    consistent_str = ", ".join(consistent) if consistent else "none"
    details: list[str] = []
    if narrow:
        details.append(f"{', '.join(narrow)} only narrowly excludes zero in the second build")
    if b1_only:
        details.append(f"{', '.join(b1_only)} cleared only in the first build")
    if b2_only:
        details.append(f"{', '.join(b2_only)} cleared only in the second build")
    detail_clause = f" ({'; '.join(details)})" if details else ""
    grade_clause = (
        "see answer-grade section below"
        if isinstance(grades, dict) and grades.get("status") == "complete"
        else "public answer grades are pending"
    )
    return (
        f"Across both index builds, clear held-out search gains held for: {consistent_str}"
        f"{detail_clause}; {grade_clause}."
    )


def build_summary_payload(
    tuning: list[dict[str, Any]],
    heldout: dict[str, Any],
    speed_rows: list[dict[str, Any]],
    grades: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the plain-language top summary from RetrievalConfig.app_default() and results."""
    app_default = RetrievalConfig.app_default()
    kept_label = f"{app_default.chunking} + {app_default.tokenizer}"
    kept_rows = [r for r in tuning if r.get("kept") and r.get("status") == "complete"]
    paired = heldout["paired_comparison"]
    first_paired = (heldout.get("first_build") or {}).get("paired_comparison")
    if heldout["final"].get("status") == "not measured yet":
        heldout_status = "Held-out final results are not measured yet."
    elif (
        paired.get("status") == "complete"
        and isinstance(first_paired, dict)
        and first_paired.get("status") == "complete"
    ):
        heldout_status = _format_two_build_heldout_status(heldout, grades)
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
