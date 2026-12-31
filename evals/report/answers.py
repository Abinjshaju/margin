"""Render held-out answer, blinded judge grade, and human agreement sections."""

from typing import Any


def fmt_opt_rate(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"


_fmt_opt_rate = fmt_opt_rate


def _has_output_tokens(answers: dict[str, Any]) -> bool:
    for entry in answers.values():
        if entry.get("status") == "complete":
            tok = entry.get("tokens") or {}
            if (tok.get("total_completion_tokens") or 0) > 0:
                return True
    return False


def _all_rates_configured(
    rates_by_role: dict[str, Any], answers: dict[str, Any], grades: dict[str, Any]
) -> bool:
    need_answer_output = _has_output_tokens(answers)
    need_judge_output = grades.get("status") == "complete"
    for role, rates in rates_by_role.items():
        if rates.get("input_per_1m") is None:
            return False
        if role == "judge" and need_judge_output and rates.get("output_per_1m") is None:
            return False
        if role == "answer" and need_answer_output and rates.get("output_per_1m") is None:
            return False
    return True


def _format_role_price_lines(rates_by_role: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for role in ("embedding", "answer", "judge"):
        rates = rates_by_role.get(role) or {}
        model = rates.get("model", "unknown")
        source = rates.get("source", "unknown")
        note = rates.get("note")
        note_str = f" ({note})" if note else ""
        in_rate = rates.get("input_per_1m")
        out_rate = rates.get("output_per_1m")
        in_str = f"${in_rate:.4f}" if in_rate is not None else "price not set"
        if role == "embedding":
            rate_str = f"input={in_str}/1M"
        else:
            out_str = f"${out_rate:.4f}" if out_rate is not None else "price not set"
            rate_str = f"input={in_str}/1M, output={out_str}/1M"
        lines.append(f"- **{role}:** `{model}`{note_str}, {rate_str} ({source})")
    return lines


def render_grades_section(grades: dict[str, Any]) -> list[str]:
    if grades["status"] != "complete":
        return ["- **Blinded judge grades (`baseline-vs-final-grades`):** not measured yet."]

    variants = grades["variants"]
    header = (
        "| Variant | Graded | Correct | Completeness | Correct Refusals "
        "| Wrong Refusals | Failed Grades |"
    )
    lines = [
        f"### Blinded Judge Grades (judge: `{grades.get('judge_model', 'unknown')}`)",
        "",
        header,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(variants):
        v = variants[name]
        lines.append(
            f"| {name} | {v['graded_count']}/{v['question_count']} "
            f"| {v['correct_rate']:.3f} | {_fmt_opt_rate(v['mean_completeness'])} "
            f"| {_fmt_opt_rate(v['correct_refusal_rate'])} "
            f"| {_fmt_opt_rate(v['wrong_refusal_rate'])} | {v['failed_count']} |"
        )

    paired = grades.get("paired_differences") or {}
    if paired:
        lines.extend(
            [
                "",
                f"Paired grade differences ({grades.get('paired_count', 0)} questions, "
                "95% bootstrap CI):",
                "",
                "| Metric | Direction | Difference | 95% CI | Interpretation |",
                "| --- | --- | ---: | --- | --- |",
            ]
        )
        for metric, entry in paired.items():
            direction = (
                "higher is better" if entry.get("higher_is_better", True) else "lower is better"
            )
            lines.append(
                f"| {metric} | {direction} | {entry['mean_diff']:+.4f} "
                f"| [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}] "
                f"| {entry['interpretation']} |"
            )
    return lines


def _render_agreement_section(agreement: dict[str, Any]) -> list[str]:
    if agreement.get("status") != "complete":
        return ["- **Human agreement (`baseline-vs-final-agreement`):** not measured yet."]
    return [
        "### Human Agreement",
        "",
        f"Sampled labels: {agreement['count']} (judge: `{agreement['judge_model']}`).",
        "",
        "| Dimension | Agreement Rate | Cohen's Kappa |",
        "| --- | ---: | ---: |",
        f"| Correct | {agreement['correct']['agreement_rate']:.3f} "
        f"| {agreement['correct']['cohens_kappa']:.3f} |",
        f"| Declined | {agreement['declined']['agreement_rate']:.3f} "
        f"| {agreement['declined']['cohens_kappa']:.3f} |",
    ]


def _fmt_answer_timing(ans: dict[str, Any]) -> str:
    timing = ans.get("timing")
    if not isinstance(timing, dict):
        return "-"
    return (
        f"{timing['p50_seconds']:.1f} / {timing['mean_seconds']:.1f} / "
        f"{timing['total_seconds']:.1f}"
    )


def _fmt_answer_citations(ans: dict[str, Any]) -> str:
    cit = ans.get("citations")
    if not isinstance(cit, dict):
        return "-"
    return (
        f"{cit['answers_with_citations']} / {cit['total_valid_citations']} / "
        f"{cit['total_invalid_citations']} / {cit['expected_citation_rate']:.3f}"
    )


def _render_answers_table(entries: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Run | Config | Passages | Questions | Prompt Tokens (Total / Mean) "
        "| Time P50 / Mean / Total (s) | Citations (With / Valid / Invalid / Expected Rate) "
        "| Commit | Equivalent Cost |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for label, ans in entries:
        if ans.get("status") != "complete":
            lines.append(
                f"| {label} (`{ans['name']}`) | - | - | not measured yet | not measured yet "
                "| not measured yet | not measured yet | - | - |"
            )
            continue
        tok = ans["tokens"]
        commit = (ans.get("commit") or "unknown")[:8]
        cfg = f"{ans.get('chunking', '-')}, {ans.get('tokenizer', '-')}"
        lines.append(
            f"| {label} (`{ans['name']}`) | {cfg} | {ans.get('passages', 5)} "
            f"| {ans['question_count']} "
            f"| {tok['total_prompt_tokens']} / {tok['mean_prompt_tokens']:.1f} "
            f"| {_fmt_answer_timing(ans)} | {_fmt_answer_citations(ans)} "
            f"| `{commit}` | {ans['equivalent_paid_cost_display']} |"
        )
    return lines


def render_answer_sections(payload: dict[str, Any]) -> list[str]:
    """Render answer token/cost, judge grade, and human agreement sections."""
    price = payload["pricing"]
    rates = price["rates_usd_per_1m"]
    rates_set = _all_rates_configured(rates, payload["answers"], payload["grades"])
    rate_status = "configured" if rates_set else "price not set"
    lines = [
        "## Held-Out Answers, Judge Grades, and Human Agreement",
        "",
        f"Equivalent paid-API rates (USD per 1M tokens, read on {price['date'] or 'not set'}, "
        f"status: {rate_status}):",
        "",
        *_format_role_price_lines(rates),
        "",
        "These runs cost $0. Equivalent paid costs are an estimate from our token counts, "
        "which come from another model's tokenizer. An embedding cost is shown only if a "
        "summary file records embedding tokens.",
        "",
        "Each answer run's provenance commit is shown in the table below; "
        "`baseline-answers.json` and the tuning answers come from the commits recorded in "
        "their own provenance rather than sharing a commit with every search run. "
        "The `normalized`-only setup (`chars-4000`, `normalized`) was never answered on "
        "held-out questions. Answer summary files do not record declined counts.",
        "",
        "### Held-Out Answers",
        "",
    ]
    heldout_entries: list[tuple[str, dict[str, Any]]] = [
        ("Baseline (5p)", payload["answers"]["baseline"]),
    ]
    if "final_p5" in payload["answers"]:
        heldout_entries.append(("Final 5p", payload["answers"]["final_p5"]))
    heldout_entries.append(("Final 12p", payload["answers"]["final"]))
    lines.extend(_render_answers_table(heldout_entries))

    tuning_answers = payload.get("tuning_answers") or []
    if any(entry.get("status") == "complete" for entry in tuning_answers):
        tuning_labels = {
            "baseline-tuning-answers": "Baseline tuning (5p)",
            "normalized-tuning-answers": "Normalized tuning (5p)",
            "tokens384-normalized-p12-tuning-answers": "Tokens-384 + normalized tuning (12p)",
        }
        tuning_entries = [
            (tuning_labels.get(entry["name"], entry["name"]), entry) for entry in tuning_answers
        ]
        lines.extend(["", "### Tuning Answers", "", *_render_answers_table(tuning_entries)])

    lines.extend(["", *render_grades_section(payload["grades"]), ""])
    lines.extend(_render_agreement_section(payload["agreement"]))
    return lines
