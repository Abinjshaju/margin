"""Render held-out answer, blinded judge grade, and human agreement sections."""

from typing import Any


def _fmt_opt_rate(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"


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


def _format_rate_table(rates_by_role: dict[str, Any]) -> str:
    parts: list[str] = []
    for role in ("embedding", "answer", "judge"):
        rates = rates_by_role.get(role) or {}
        in_rate = rates.get("input_per_1m")
        out_rate = rates.get("output_per_1m")
        in_str = f"${in_rate:.4f}" if in_rate is not None else "price not set"
        if role == "embedding":
            parts.append(f"{role} input={in_str}/1M")
        else:
            out_str = f"${out_rate:.4f}" if out_rate is not None else "price not set"
            parts.append(f"{role} input={in_str}/1M, output={out_str}/1M")
    return "; ".join(parts)


def _render_grades_section(grades: dict[str, Any]) -> list[str]:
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


def render_answer_sections(payload: dict[str, Any]) -> list[str]:
    """Render answer token/cost, judge grade, and human agreement sections."""
    price = payload["pricing"]
    rates = price["rates_usd_per_1m"]
    rates_set = _all_rates_configured(rates, payload["answers"], payload["grades"])
    rate_status = "configured" if rates_set else "price not set"
    lines = [
        "## Held-Out Answers, Judge Grades, and Human Agreement",
        "",
        f"Price table: {price['name']} ({price['source']}, "
        f"date: {price['date'] or 'not set'}, status: {rate_status}; "
        f"rates per 1M tokens: {_format_rate_table(rates)}).",
        "",
    ]
    for label, key, fname in (
        ("Baseline answers", "baseline", "baseline-answers"),
        ("Final answers", "final", "final-answers"),
    ):
        ans = payload["answers"][key]
        if ans["status"] != "complete":
            lines.append(f"- **{label} (`{fname}`):** not measured yet.")
        else:
            tok = ans["tokens"]
            lines.append(
                f"- **{label} (`{fname}`, `{ans.get('model', 'unknown')}`, "
                f"{ans.get('passages', 5)} passages):** "
                f"{ans['question_count']} questions, "
                f"{tok['total_prompt_tokens']} prompt tokens, "
                f"{tok['total_completion_tokens']} completion tokens, "
                f"equivalent paid cost: {ans['equivalent_paid_cost_display']}."
            )
    lines.extend(["", *_render_grades_section(payload["grades"]), ""])
    lines.extend(_render_agreement_section(payload["agreement"]))
    return lines
