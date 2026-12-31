"""Build payload and render plain-English Markdown for Stage 1b."""

from typing import Any

from evals.report import answers as report_answers
from evals.report import outcomes as report_outcomes
from evals.report.schemas import AnswerSummary, GradesSummary
from evals.report.stage1b_inputs import STAGE1B_AFTER, STAGE1B_BEFORE, Stage1bInputs


def verdict_from_interval(ci_low: float, ci_high: float) -> str:
    """Return plain-English verdict wording from a paired 95% CI."""
    if ci_low > 0.0:
        return "clearly better"
    if ci_high < 0.0:
        return "clearly worse"
    return "could be chance"


def _build_verdict_sentence(verdict: str, correct_diff: dict[str, Any]) -> str:
    ci = f"[{correct_diff['ci_low']:+.4f}, {correct_diff['ci_high']:+.4f}]"
    diff = f"{correct_diff['mean_diff']:+.4f}"
    if verdict == "could be chance":
        return (
            f"On held-out answer correctness, the difference between `{STAGE1B_AFTER}` and "
            f"`{STAGE1B_BEFORE}` could be chance (paired difference {diff}, 95% CI {ci})."
        )
    return (
        f"On held-out answer correctness, `{STAGE1B_AFTER}` is {verdict} than "
        f"`{STAGE1B_BEFORE}` (paired difference {diff}, 95% CI {ci})."
    )


def _enrich_answer_entry(name: str, summary: AnswerSummary) -> dict[str, Any]:
    entry = report_outcomes._answer_entry(name, summary)
    settings = summary.provenance.settings
    entry["plan_failures"] = summary.plan_failures
    entry["expand"] = settings.expand
    entry["steps"] = settings.steps
    entry["questions"] = settings.questions
    entry["prompt_tokens"] = settings.prompt_tokens
    entry["by_type"] = dict(summary.by_type)
    return entry


def _build_by_type_rows(grades: GradesSummary) -> list[dict[str, Any]]:
    b_types = grades.variants[STAGE1B_BEFORE].by_type
    a_types = grades.variants[STAGE1B_AFTER].by_type
    rows: list[dict[str, Any]] = []
    for qtype in sorted(set(b_types) | set(a_types)):
        b = b_types.get(qtype)
        a = a_types.get(qtype)
        qcount = b.question_count if b is not None else (a.question_count if a is not None else 0)
        rows.append(
            {
                "type": qtype,
                "question_count": qcount,
                "before": b.model_dump() if b is not None else None,
                "after": a.model_dump() if a is not None else None,
            }
        )
    return rows


def build_stage1b_payload(inputs: Stage1bInputs) -> dict[str, Any]:
    """Build the deterministic JSON payload for docs/evaluation/stage-1b.json."""
    grades_payload = report_outcomes.build_grades_payload(inputs.grades)
    correct_diff = grades_payload["paired_differences"]["correct"]
    verdict = verdict_from_interval(correct_diff["ci_low"], correct_diff["ci_high"])
    qcount = inputs.before.question_count
    return {
        "caveat": (
            f"These results use {qcount} held-out questions from a 20,000-document sample of "
            "EnterpriseRAG-Bench. The question-type mix differs from Stage 1, so these scores "
            "are not comparable with Stage 1's 54.5% or the 500,000-document leaderboard."
        ),
        "verdict": verdict,
        "verdict_sentence": _build_verdict_sentence(verdict, correct_diff),
        "before": _enrich_answer_entry("stage1b-before-answers", inputs.before),
        "after": _enrich_answer_entry("stage1b-after-answers", inputs.after),
        "grades": grades_payload,
        "by_type": _build_by_type_rows(inputs.grades),
        "timing_scope": "answer generation only, not search or planning",
    }


def _fmt_timing_pair(entry: dict[str, Any]) -> str:
    timing = entry.get("timing")
    if not isinstance(timing, dict):
        return "-"
    return f"{timing['p50_seconds']:.1f}s / {timing['p95_seconds']:.1f}s"


def _fmt_refusals(variant_stats: dict[str, Any]) -> str:
    correct_r = report_answers.fmt_opt_rate(variant_stats.get("correct_refusal_rate"))
    wrong_r = report_answers.fmt_opt_rate(variant_stats.get("wrong_refusal_rate"))
    return (
        f"correct={variant_stats.get('correct_refusals', 0)} ({correct_r}), "
        f"wrong={variant_stats.get('wrong_refusals', 0)} ({wrong_r})"
    )


def _render_what_changed(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    budget = after.get("prompt_tokens")
    budget_text = f" within the {budget:,}-token prompt budget" if isinstance(budget, int) else ""
    return [
        "## What Changed",
        "",
        f"- **`{STAGE1B_BEFORE}` (original pipeline):** `{before['chunking']}`, "
        f"`{before['tokenizer']}`, {before['passages']} passages, single-step search, "
        "raw matching passages.",
        f"- **`{STAGE1B_AFTER}` (current default):** `{after['chunking']}`, "
        f"`{after['tokenizer']}`, {after['passages']} matching places, search in steps, "
        f"and surrounding text around each match{budget_text}.",
    ]


def _render_result_table(payload: dict[str, Any]) -> list[str]:
    before = payload["before"]
    after = payload["after"]
    grades = payload["grades"]
    b_grade = grades["variants"][STAGE1B_BEFORE]
    a_grade = grades["variants"][STAGE1B_AFTER]
    paired = grades["paired_differences"]
    correct = paired["correct"]
    completeness = paired.get("completeness")
    wrong_refusal = paired.get("wrong_refusal")
    comp_cell = (
        f"{completeness['mean_diff']:+.4f} "
        f"[{completeness['ci_low']:+.4f}, {completeness['ci_high']:+.4f}] "
        f"({completeness['interpretation']})"
        if completeness is not None
        else "-"
    )
    refusal_cell = (
        f"wrong_refusal {wrong_refusal['mean_diff']:+.4f} "
        f"[{wrong_refusal['ci_low']:+.4f}, {wrong_refusal['ci_high']:+.4f}] "
        f"({wrong_refusal['interpretation']})"
        if wrong_refusal is not None
        else "-"
    )
    b_inv = (before.get("citations") or {}).get("total_invalid_citations", "-")
    a_inv = (after.get("citations") or {}).get("total_invalid_citations", "-")
    b_plans = before["plan_failures"] if before["plan_failures"] is not None else "n/a"
    return [
        "## Result",
        "",
        payload["verdict_sentence"],
        "",
        "| Metric | `stage1b-before` | `stage1b-after` | Paired Difference (95% CI) |",
        "| --- | ---: | ---: | --- |",
        f"| Graded | {b_grade['graded_count']}/{b_grade['question_count']} "
        f"| {a_grade['graded_count']}/{a_grade['question_count']} "
        f"| {grades.get('paired_count', 0)} paired |",
        f"| Correct answers | {b_grade['correct_rate']:.3f} | {a_grade['correct_rate']:.3f} "
        f"| {correct['mean_diff']:+.4f} [{correct['ci_low']:+.4f}, {correct['ci_high']:+.4f}] "
        f"({payload['verdict']}) |",
        f"| Completeness | {report_answers.fmt_opt_rate(b_grade['mean_completeness'])} "
        f"| {report_answers.fmt_opt_rate(a_grade['mean_completeness'])} | {comp_cell} |",
        f"| Declined (refusals) | {_fmt_refusals(b_grade)} | {_fmt_refusals(a_grade)} "
        f"| {refusal_cell} |",
        f"| Median / P95 answer time | {_fmt_timing_pair(before)} | {_fmt_timing_pair(after)} "
        "| answer generation only, not search or planning |",
        f"| Invalid citations | {b_inv} | {a_inv} | - |",
        f"| Failed plans | {b_plans} | {after['plan_failures']} | - |",
        f"| Failed grades | {b_grade['failed_count']} | {a_grade['failed_count']} | - |",
    ]


def _render_by_type_table(by_type: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Results by Question Type",
        "",
        "Small question-type groups show nothing alone and have wide uncertainty.",
        "",
        "| Type | Questions | Graded (Before / After) | Correct (Before / After) "
        "| Completeness (Before / After) |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in by_type:
        b = row["before"]
        a = row["after"]
        graded_str = f"{b['graded_count'] if b else '-'} / {a['graded_count'] if a else '-'}"
        corr_str = (
            (f"{b['correct_rate']:.3f}" if b else "-")
            + " / "
            + (f"{a['correct_rate']:.3f}" if a else "-")
        )
        comp_str = (
            (report_answers.fmt_opt_rate(b.get("mean_completeness")) if b else "-")
            + " / "
            + (report_answers.fmt_opt_rate(a.get("mean_completeness")) if a else "-")
        )
        lines.append(
            f"| {row['type']} | {row['question_count']} | {graded_str} | {corr_str} | {comp_str} |"
        )
    return lines


def _render_method_and_limits(payload: dict[str, Any]) -> list[str]:
    before = payload["before"]
    grades = payload["grades"]
    qcount = before["question_count"]
    return [
        "## Method and Limits",
        "",
        "- **Tuning selection:** Setups were chosen on 100 separate tuning questions with a "
        "private judge whose scores are not published.",
        "- **Changes considered:** Three changes were considered (text around matches, search "
        "in steps, and a stronger answering model). The stronger answering model was not "
        "tested because the test machine lacks the memory.",
        f"- **Held-out set:** The {qcount} unused held-out questions were used once.",
        "- **Post-final private check:** After both runs were final, the private judge also "
        "graded these answers; that changed no decision and its scores are not published.",
        "- **Type mix:** Because earlier Stage 1 runs already used the first 100 held-out "
        "questions, the question-type mix here differs from Stage 1 and is not comparable "
        "with Stage 1's 54.5%.",
        f"- **Same local model:** Both runs used the same local answering model "
        f"(`{before['model']}`).",
        "- **Corpus sample:** Evaluation used a 20,000-document sample from EnterpriseRAG-Bench.",
        f"- **Public AI judge:** Graded by one public AI judge (`{grades['judge_model']}`), "
        "whose Stage 1 agreement with a person was 48 of 50 (that check was on Stage 1 "
        "answers, not these Stage 1b answers).",
    ]


def render_stage1b_markdown(payload: dict[str, Any]) -> str:
    """Render the plain-English Stage 1b evaluation report in Markdown."""
    sections = [
        "# Stage 1b Answer Quality Evaluation",
        "",
        f"> **Caveat:** {payload['caveat']}",
        "",
        *_render_what_changed(payload["before"], payload["after"]),
        "",
        *_render_result_table(payload),
        "",
        *report_answers.render_grades_section(payload["grades"]),
        "",
        *_render_by_type_table(payload["by_type"]),
        "",
        *_render_method_and_limits(payload),
        "",
    ]
    return "\n".join(sections)
