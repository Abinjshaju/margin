"""Load and cross-validate Stage 1b held-out answer and grade summaries."""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from evals.identity import fingerprint
from evals.report import inputs as report_inputs
from evals.report.schemas import AnswerSummary, GradesSummary

STAGE1B_BEFORE = "stage1b-before"
STAGE1B_AFTER = "stage1b-after"
STAGE1B_BEFORE_FILE = "stage1b-before-answers.json"
STAGE1B_AFTER_FILE = "stage1b-after-answers.json"
STAGE1B_GRADES_FILE = "stage1b-before-vs-stage1b-after-grades.json"
STAGE1B_FILES: tuple[str, ...] = (
    STAGE1B_BEFORE_FILE,
    STAGE1B_AFTER_FILE,
    STAGE1B_GRADES_FILE,
)

STAGE1B_EXPECTED_QUESTIONS = 100
STAGE1B_BEFORE_PASSAGES = 5
STAGE1B_AFTER_PASSAGES = 8


@dataclass(frozen=True)
class Stage1bInputs:
    before: AnswerSummary
    after: AnswerSummary
    grades: GradesSummary
    before_fingerprint: str
    after_fingerprint: str


def stage1b_missing_files(results_dir: Path) -> list[str]:
    """Return missing Stage 1b summary filenames in results_dir."""
    return [name for name in STAGE1B_FILES if not (results_dir / name).exists()]


def answer_model_name(summary: AnswerSummary) -> str:
    """Return the chat/answer model name recorded in an answer summary."""
    models = summary.provenance.models
    return models.chat or models.answer or "unknown"


def _load_answer_with_fingerprint(path: Path) -> tuple[AnswerSummary, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable summary {path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Summary must be a JSON object: {path.name}")
    raw_prov = raw.get("provenance")
    if not isinstance(raw_prov, dict):
        raise ValueError(f"{path.name}: provenance must be a JSON object")
    try:
        summary = AnswerSummary.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first["loc"]) or "root"
        raise ValueError(f"{path.name}: invalid field {loc!r}: {first['msg']}") from exc
    return summary, fingerprint(raw_prov)


def _validate_answer_summary(
    name: str,
    expected_variant: str,
    summary: AnswerSummary,
    *,
    expand: bool,
    steps: bool,
    passages: int,
) -> None:
    settings = summary.provenance.settings
    if settings.partial is True:
        raise ValueError(f"Refusing partial Stage 1b summary: {name}")
    if settings.split != "heldout":
        raise ValueError(f"{name} has split {settings.split!r}, expected 'heldout'")
    if settings.variant != expected_variant:
        raise ValueError(f"{name} has variant {settings.variant!r}, expected {expected_variant!r}")
    if settings.questions != "unused":
        raise ValueError(f"{name} has questions {settings.questions!r}, expected 'unused'")
    if summary.question_count != STAGE1B_EXPECTED_QUESTIONS:
        raise ValueError(
            f"{name} has question_count {summary.question_count}, "
            f"expected {STAGE1B_EXPECTED_QUESTIONS}"
        )
    if settings.expand is not expand:
        raise ValueError(f"{name} has expand={settings.expand!r}, expected {expand!r}")
    if settings.steps is not steps:
        raise ValueError(f"{name} has steps={settings.steps!r}, expected {steps!r}")
    if settings.passages != passages:
        raise ValueError(f"{name} has passages={settings.passages!r}, expected {passages!r}")
    if steps and summary.plan_failures is None:
        raise ValueError(f"{name} is missing plan_failures for stepped run")


def _validate_answer_pair(before: AnswerSummary, after: AnswerSummary) -> None:
    _validate_answer_summary(
        STAGE1B_BEFORE_FILE,
        STAGE1B_BEFORE,
        before,
        expand=False,
        steps=False,
        passages=STAGE1B_BEFORE_PASSAGES,
    )
    _validate_answer_summary(
        STAGE1B_AFTER_FILE,
        STAGE1B_AFTER,
        after,
        expand=True,
        steps=True,
        passages=STAGE1B_AFTER_PASSAGES,
    )
    if (before.by_type or after.by_type) and before.by_type != after.by_type:
        raise ValueError("Stage 1b summaries differ in question-type counts")

    b_prov, a_prov = before.provenance, after.provenance
    for field in (
        "dataset_revision",
        "sample_hash",
        "sample_text_hash",
        "prompt_sha256",
        "context_limit",
        "provider_fingerprint",
        "chat_provider_fingerprint",
    ):
        if getattr(b_prov, field) != getattr(a_prov, field):
            raise ValueError(f"Stage 1b summaries differ in {field}")

    if answer_model_name(before) != answer_model_name(after):
        raise ValueError(
            f"Stage 1b summaries used different chat models: "
            f"{answer_model_name(before)} != {answer_model_name(after)}"
        )
    if b_prov.models.embedding != a_prov.models.embedding:
        raise ValueError(
            f"Stage 1b summaries used different embedding models: "
            f"{b_prov.models.embedding} != {a_prov.models.embedding}"
        )
    if b_prov.models.reranker != a_prov.models.reranker:
        raise ValueError(
            f"Stage 1b summaries used different reranker models: "
            f"{b_prov.models.reranker} != {a_prov.models.reranker}"
        )


def _validate_grades_models(before: AnswerSummary, grades: GradesSummary) -> None:
    g_models = grades.provenance.models
    if g_models is None:
        return
    b_models = before.provenance.models
    g_chat = g_models.chat or g_models.answer
    if g_chat is not None and g_chat != answer_model_name(before):
        raise ValueError("Stage 1b grades differ from answer summaries in chat model")
    if g_models.embedding is not None and g_models.embedding != b_models.embedding:
        raise ValueError("Stage 1b grades differ from answer summaries in embedding model")
    if g_models.reranker is not None and g_models.reranker != b_models.reranker:
        raise ValueError("Stage 1b grades differ from answer summaries in reranker model")


def _validate_grades_provenance(
    before: AnswerSummary,
    grades: GradesSummary,
    before_fp: str,
    after_fp: str,
) -> None:
    b_prov, g_prov = before.provenance, grades.provenance
    if g_prov.before_variant is not None and g_prov.before_variant != STAGE1B_BEFORE:
        raise ValueError(
            f"Stage 1b grades before_variant {g_prov.before_variant!r} != {STAGE1B_BEFORE!r}"
        )
    if g_prov.after_variant is not None and g_prov.after_variant != STAGE1B_AFTER:
        raise ValueError(
            f"Stage 1b grades after_variant {g_prov.after_variant!r} != {STAGE1B_AFTER!r}"
        )
    if not g_prov.before_fingerprint or g_prov.before_fingerprint != before_fp:
        raise ValueError("Stage 1b grades before_fingerprint does not match before summary")
    if not g_prov.after_fingerprint or g_prov.after_fingerprint != after_fp:
        raise ValueError("Stage 1b grades after_fingerprint does not match after summary")

    for field in (
        "dataset_revision",
        "sample_hash",
        "sample_text_hash",
        "prompt_sha256",
        "context_limit",
    ):
        g_val = getattr(g_prov, field)
        if g_val is not None and g_val != getattr(b_prov, field):
            raise ValueError(f"Stage 1b grades differ from answer summaries in {field}")

    _validate_grades_models(before, grades)


def _validate_grade_variants(
    before: AnswerSummary, after: AnswerSummary, grades: GradesSummary
) -> None:
    for variant, ans in ((STAGE1B_BEFORE, before), (STAGE1B_AFTER, after)):
        if variant not in grades.variants:
            raise ValueError(f"Stage 1b grades missing variant {variant!r}")
        g_var = grades.variants[variant]
        if g_var.question_count != ans.question_count:
            raise ValueError(
                f"Stage 1b grades for {variant} have question_count {g_var.question_count}, "
                f"expected {ans.question_count}"
            )
        if ans.by_type and g_var.by_type:
            grade_counts = {k: v.question_count for k, v in g_var.by_type.items()}
            if grade_counts != ans.by_type:
                raise ValueError(f"Stage 1b grades for {variant} differ in question-type counts")
    if grades.paired_differences.correct is None:
        raise ValueError("Stage 1b grades missing paired_differences.correct")


def load_stage1b_inputs(results_dir: Path) -> Stage1bInputs:
    """Load, parse, and cross-validate the three Stage 1b result files."""
    before, before_fp = _load_answer_with_fingerprint(results_dir / STAGE1B_BEFORE_FILE)
    after, after_fp = _load_answer_with_fingerprint(results_dir / STAGE1B_AFTER_FILE)
    grades = report_inputs.parse_json_model(results_dir / STAGE1B_GRADES_FILE, GradesSummary)
    if grades is None:
        raise ValueError("Missing Stage 1b grades file")

    _validate_answer_pair(before, after)
    _validate_grades_provenance(before, grades, before_fp, after_fp)
    _validate_grade_variants(before, after, grades)
    return Stage1bInputs(
        before=before,
        after=after,
        grades=grades,
        before_fingerprint=before_fp,
        after_fingerprint=after_fp,
    )
