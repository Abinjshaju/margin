"""Render search, tuning, held-out, and speed sections from the report payload."""

from typing import Any

from evals.metrics import RETRIEVAL_METRICS


def _fmt_interval(entry: dict[str, Any]) -> str:
    return (
        f"{entry['mean_diff']:+.4f} "
        f"[{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}] "
        f"({entry['interpretation']})"
    )


def _fmt_stage_ms(stages: dict[str, Any], key: str) -> str:
    stage = stages.get(key)
    if not isinstance(stage, dict):
        return "-"
    return f"{stage['p50']:.1f} / {stage['p95']:.1f}"


def _render_means_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 "
        "| Recall@25 | MRR@10 | nDCG@10 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row.get("status") != "complete":
            lines.append(
                f"| {row['name']} | {row['chunking']} | {row['tokenizer']} "
                "| not measured yet | not measured yet | not measured yet | not measured yet "
                "| not measured yet | not measured yet |"
            )
            continue
        m = row["means"]
        p_r5 = (
            f"{m['passage_recall@5']:.4f}"
            if isinstance(m.get("passage_recall@5"), (int, float))
            else "not measured yet"
        )
        lines.append(
            f"| {row['name']} | {row['chunking']} | {row['tokenizer']} | {row['question_count']} "
            f"| {m['recall@5']:.4f} | {p_r5} | {m['recall@25']:.4f} "
            f"| {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} |"
        )
    return lines


def _render_tuning_changes(tuning: list[dict[str, Any]]) -> list[str]:
    complete_rows = [r for r in tuning if r.get("status") == "complete"]
    qcount_label = (
        f"{complete_rows[0]['question_count']} scorable tuning questions"
        if complete_rows
        else "not measured yet"
    )
    lines = [f"All tuning variants tested (`hybrid-rerank`, {qcount_label}):"]
    for row in tuning:
        kept_tag = " **[kept]**" if row["kept"] else ""
        base = f"- `{row['name']}` (`{row['chunking']}`, `{row['tokenizer']}`){kept_tag}"
        if row.get("status") != "complete":
            lines.append(f"{base}: not measured yet.")
            continue
        comp = row.get("comparison")
        if comp is None:
            if row["name"] == "baseline-tuning":
                lines.append(f"{base}: reference baseline.")
            else:
                lines.append(f"{base}: interval not measured yet.")
            continue
        ndcg, r5 = comp["ndcg@10"], comp["recall@5"]
        caveat = (
            " Note: 95% CI includes zero."
            if row["kept"] and ndcg["ci_low"] <= 0.0 <= ndcg["ci_high"]
            else ""
        )
        lines.append(
            f"{base}: nDCG@10 {_fmt_interval(ndcg)}; Recall@5 {_fmt_interval(r5)}.{caveat}"
        )
    return lines


def _render_tuning_intervals(tuning: list[dict[str, Any]]) -> list[str]:
    lines = [
        "### Tuning Paired Differences vs Baseline (`hybrid-rerank`, 95% bootstrap CI)",
        "",
        "| Variant | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in tuning:
        if row["name"] == "baseline-tuning":
            continue
        if row.get("status") != "complete":
            lines.append(
                f"| {row['name']} | not measured yet | not measured yet | not measured yet "
                "| not measured yet | not measured yet |"
            )
            continue
        comp = row.get("comparison")
        if comp is None:
            missing_cell = f"interval not measured yet (`baseline-vs-{row['name']}`)"
            lines.append(
                f"| {row['name']} | {missing_cell} | {missing_cell} "
                f"| {missing_cell} | {missing_cell} | {missing_cell} |"
            )
        else:
            p_r5 = (
                _fmt_interval(comp["passage_recall@5"])
                if "passage_recall@5" in comp
                else "not measured yet"
            )
            lines.append(
                f"| {row['name']} | {_fmt_interval(comp['recall@5'])} | {p_r5} "
                f"| {_fmt_interval(comp['recall@25'])} | {_fmt_interval(comp['mrr@10'])} "
                f"| {_fmt_interval(comp['ndcg@10'])} |"
            )
    return lines


def _fmt_rebuild_line(label: str, entry: dict[str, Any]) -> str:
    ref, reb = entry["reference"], entry["rebuilt"]
    rm, bm = ref["means"], reb["means"]
    diffs = entry["abs_diffs"]
    return (
        f"- **{label}:** `{ref['name']}` (`recall@5={rm['recall@5']:.4f}`, "
        f"`mrr@10={rm['mrr@10']:.4f}`, `ndcg@10={rm['ndcg@10']:.4f}`) vs `{reb['name']}` "
        f"(`recall@5={bm['recall@5']:.4f}`, `mrr@10={bm['mrr@10']:.4f}`, "
        f"`ndcg@10={bm['ndcg@10']:.4f}`, absolute rebuild difference "
        f"`recall@5={diffs['recall@5']:.4f}`, `recall@25={diffs['recall@25']:.4f}`, "
        f"`mrr@10={diffs['mrr@10']:.4f}`, `ndcg@10={diffs['ndcg@10']:.4f}`)."
    )


def _render_rebuild_variance(variance: dict[str, Any] | None) -> list[str]:
    lines = ["## Chroma Approximate Index Variance", ""]
    if variance is None:
        lines.append("- `baseline-cached-tuning`: not measured yet.")
        return lines
    if "tuning" in variance or "heldout" in variance:
        lines.append(
            "Rebuilding Chroma's approximate HNSW index changes scores slightly even with "
            "identical settings (`chars-4000`, `whitespace`), measured across the two index builds:"
        )
        lines.append("")
        if isinstance(variance.get("tuning"), dict):
            lines.append(_fmt_rebuild_line("Tuning", variance["tuning"]))
        if isinstance(variance.get("heldout"), dict):
            lines.append(_fmt_rebuild_line("Held-out", variance["heldout"]))
        lines.append("")
        lines.append(
            "The 95% confidence intervals cover the choice of questions, not rebuild variation, "
            "so a difference no larger than the measured rebuild difference for that metric should "
            "not be trusted even when its interval excludes zero "
            "(labelled `within rebuild variation`)."
        )
        return lines

    ref, reb = variance["reference"], variance["rebuilt"]
    rm, bm = ref["means"], reb["means"]
    diffs = variance["abs_diffs"]
    lines.append(
        "Rebuilding Chroma's approximate HNSW index changes scores slightly even with identical "
        f"settings (`{ref['chunking']}`, `{ref['tokenizer']}`): `{ref['name']}` "
        f"(`recall@5={rm['recall@5']:.4f}`, `mrr@10={rm['mrr@10']:.4f}`, "
        f"`ndcg@10={rm['ndcg@10']:.4f}`) vs `{reb['name']}` (`recall@5={bm['recall@5']:.4f}`, "
        f"`mrr@10={bm['mrr@10']:.4f}`, `ndcg@10={bm['ndcg@10']:.4f}`, "
        f"absolute rebuild difference `recall@5={diffs['recall@5']:.4f}`, "
        f"`ndcg@10={diffs['ndcg@10']:.4f}`)."
    )
    lines.append(
        "The 95% confidence intervals cover the choice of questions, not rebuild variation, so a "
        "difference no larger than the measured rebuild difference for that metric should not be "
        "trusted even when its interval excludes zero (labelled `within rebuild variation`)."
    )
    if not variance.get("comparison_present", True):
        lines.append("- `baseline-vs-baseline-cached-tuning`: not measured yet.")
    return lines


def _render_heldout_side_by_side(heldout: dict[str, Any]) -> list[str]:
    first = heldout["first_build"]
    rows: list[dict[str, Any]] = []
    for build_label, build_data in (("Build 1", first), ("Build 2", heldout)):
        for key in ("baseline", "final"):
            row = build_data[key]
            if row.get("status") != "not measured yet":
                rows.append({**row, "name": f"{build_label}: {row['name']}"})
            else:
                rows.append({**row, "name": f"{build_label}: {row['name']}"})
    lines = _render_means_table(rows)

    p1 = first.get("paired_comparison", {})
    p2 = heldout.get("paired_comparison", {})
    if p1.get("status") == "complete" and p2.get("status") == "complete":
        m1, m2 = p1["metrics"], p2["metrics"]
        consistent = set(heldout.get("consistent_clear_improvements") or [])
        lines.extend(
            [
                "",
                "Paired `baseline` vs `final` held-out (`hybrid-rerank`, 95% bootstrap CI, "
                "both index builds):",
                "",
                "| Metric | Build 1 | Build 2 | Clear in Both Builds? |",
                "| --- | --- | --- | --- |",
            ]
        )
        for metric in RETRIEVAL_METRICS:
            clear_both = "yes" if metric in consistent else "no"
            lines.append(
                f"| `{metric}` | {_fmt_interval(m1[metric])} | {_fmt_interval(m2[metric])} "
                f"| {clear_both} |"
            )
        p_r5_2 = (
            _fmt_interval(m2["passage_recall@5"])
            if "passage_recall@5" in m2
            else "not measured yet"
        )
        lines.append(
            f"| `passage_recall@5` | not measured yet | {p_r5_2} | no (measured in Build 2 only) |"
        )
        consistent_list = ", ".join(f"`{m}`" for m in RETRIEVAL_METRICS if m in consistent)
        narrow = heldout.get("narrow_consistent_metrics") or []
        narrow_note = (
            f" ({', '.join(f'`{m}`' for m in narrow)} only narrowly excludes zero in Build 2: "
            "its lower 95% CI bound is smaller than the measured rebuild difference)"
            if narrow
            else ""
        )
        lines.extend(
            [
                "",
                f"Gains that stay clear in both builds: {consistent_list or 'none'}{narrow_note}.",
            ]
        )
    return lines


def _render_heldout_by_types(heldout: dict[str, Any], suffix: str = "") -> list[str]:
    lines: list[str] = []
    for label, key in (
        (f"Baseline (`baseline-heldout`{suffix})", "baseline"),
        (f"Final (`final-heldout`{suffix})", "final"),
    ):
        if heldout[key].get("status") != "not measured yet" and heldout[key].get("by_type"):
            lines.extend(["", *_render_by_type_table(label, heldout[key])])
    return lines


def _render_heldout_section(heldout: dict[str, Any]) -> list[str]:
    lines = ["## Held-Out Results", ""]
    if "first_build" in heldout:
        lines.extend(_render_heldout_side_by_side(heldout))
        if heldout.get("setup_rows"):
            lines.extend(
                [
                    "",
                    "### Held-Out Scores by Retrieval Setup (Build 2)",
                    "",
                    *_render_means_table(heldout["setup_rows"]),
                ]
            )
        lines.extend(_render_heldout_by_types(heldout, ", Build 2"))
        return lines

    heldout_rows = [
        heldout[k] for k in ("baseline", "final") if heldout[k].get("status") != "not measured yet"
    ]
    if heldout_rows:
        lines.extend(_render_means_table(heldout_rows))
        lines.extend(_render_heldout_by_types(heldout))
    for key, fname in (("baseline", "baseline-heldout"), ("final", "final-heldout")):
        if heldout[key].get("status") == "not measured yet":
            lines.extend(["", f"- `{fname}`: not measured yet."])
    paired = heldout["paired_comparison"]
    if paired["status"] == "not measured yet":
        lines.append(
            "- Held-out paired bootstrap comparison (`baseline-vs-final-heldout`): "
            "not measured yet."
        )
        return lines
    lines.extend(["", "Paired `baseline` vs `final` held-out (`hybrid-rerank`, 95% bootstrap CI):"])
    for metric in RETRIEVAL_METRICS:
        lines.append(f"- `{metric}`: {_fmt_interval(paired['metrics'][metric])}")
    if "passage_recall@5" in paired["metrics"]:
        lines.append(
            f"- `passage_recall@5`: {_fmt_interval(paired['metrics']['passage_recall@5'])}"
        )
    else:
        lines.append("- `passage_recall@5`: not measured yet.")
    return lines


def _render_by_type_table(label: str, row: dict[str, Any]) -> list[str]:
    lines = [
        f"### Held-Out Scores by Question Type — {label}",
        "",
        "Small question-type groups have wider uncertainty and are noisy.",
        "",
        "| Type | Questions | Recall@5 | Recall@25 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for qtype, group in sorted(row["by_type"].items()):
        m = group["means"]
        lines.append(
            f"| {qtype} | {group['question_count']} "
            f"| {m['recall@5']:.4f} | {m['recall@25']:.4f} "
            f"| {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} |"
        )
    return lines


def _reuse_label(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _render_speed_section(speed_rows: list[dict[str, Any]]) -> list[str]:
    complete_rows = [r for r in speed_rows if r.get("status") == "complete"]
    no_reuse = [f"`{r['name']}`" for r in complete_rows if r["keyword_index_reused"] is False]
    reused = [f"`{r['name']}`" for r in complete_rows if r["keyword_index_reused"] is True]
    unknown = [f"`{r['name']}`" for r in complete_rows if r["keyword_index_reused"] is None]
    reuse_notes: list[str] = []
    if no_reuse:
        reuse_notes.append(f"Runs without BM25 reuse: {', '.join(no_reuse)}.")
    if reused:
        reuse_notes.append(f"Runs with in-memory BM25 reuse: {', '.join(reused)}.")
    if unknown:
        reuse_notes.append(f"Runs with unknown BM25 reuse status: {', '.join(unknown)}.")

    header = (
        "| Run | Split | Machine | Keyword Index Reused | Embedding (ms) | Dense (ms) "
        "| Keyword (ms) | Fusion (ms) | Rerank (ms) | Total (ms) |"
    )
    lines = [
        "## Speed per Step",
        "",
        "P50 / P95 latency in milliseconds (`hybrid-rerank`), with embedding time in its own "
        "column. Speeds are only comparable between runs with the same keyword-index reuse "
        f"setting. {' '.join(reuse_notes)}",
        "",
        "The app as it was before Stage 1 could not run keyword search on this corpus: reading "
        "every passage at once exceeded a SQLite limit. Every run here, the baseline included, "
        "has the fix, which reads passages in batches without changing their order.",
        "",
        header,
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in speed_rows:
        if row.get("status") != "complete":
            lines.append(
                f"| {row['name']} | {row['split']} | not measured yet | not measured yet "
                "| not measured yet | not measured yet | not measured yet | not measured yet "
                "| not measured yet | not measured yet |"
            )
            continue
        stages = row["stages_ms"]
        lines.append(
            f"| {row['name']} | {row['split']} | {row['machine']} "
            f"| {_reuse_label(row['keyword_index_reused'])} "
            f"| {_fmt_stage_ms(stages, 'embedding')} | {_fmt_stage_ms(stages, 'dense')} "
            f"| {_fmt_stage_ms(stages, 'keyword')} | {_fmt_stage_ms(stages, 'fusion')} "
            f"| {_fmt_stage_ms(stages, 'rerank')} | {_fmt_stage_ms(stages, 'total')} |"
        )
    return lines


def render_search_sections(payload: dict[str, Any]) -> list[str]:
    """Render summary, tuning, Chroma variance, dataset, held-out, and speed sections."""
    summary, tuning = payload["summary"], payload["tuning"]
    repeated = payload["repeated_ids"]
    return [
        "# Stage 1 Retrieval Quality Evaluation",
        "",
        f"> **Caveat:** {payload['caveat']}",
        "",
        "## Summary",
        "",
        f"- **Tested:** {summary['tested_tuning_count']} tuning candidate changes and "
        "held-out runs.",
        f"- **Kept at the end of Stage 1 (original pipeline, `RetrievalConfig.baseline()`):** "
        f"`{summary['kept_config']}`. The app's default has since changed to search in steps "
        "with the text around each match, and its public held-out test has not run yet.",
        f"- **Held-out outcome:** {summary['heldout_status']}",
        f"- **Speed:** {summary['speed_summary']}",
        "",
        "## Selection Rule and All Tried Changes",
        "",
        payload["selection_rule"],
        "",
        *_render_tuning_changes(tuning),
        "",
        "## Tuning Results",
        "",
        "Passage Recall@5 is the share of expected documents found in the first 5 raw "
        "retrieved passages (with repeats counted). It matches the 5-passage answer runs only; "
        "12-passage runs receive additional context, and this metric is not their full-context "
        "coverage or an answer-quality score.",
        "",
        *_render_means_table(tuning),
        "",
        *_render_tuning_intervals(tuning),
        "",
        *_render_rebuild_variance(payload["rebuild_variance"]),
        "",
        "## Dataset Repeated Document IDs",
        "",
        f"The dataset contains {len(repeated)} repeated document IDs ({', '.join(repeated)}). "
        "Repeated filler IDs are excluded from sampling and source shares; expected repeats "
        "count once after sorting rows by `(title, content)` and joining nonempty texts "
        "with a blank line.",
        "",
        *_render_heldout_section(payload["heldout"]),
        "",
        *_render_speed_section(payload["speed"]),
    ]
