from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from evals.identity import fingerprint
from evals.report.build import generate_report
from evals.results import RESULTS_DIR

MANIFEST_PATH = Path(__file__).resolve().parents[3] / "evals" / "manifest.json"

_BY_TYPE = {
    "basic": 30,
    "completeness": 1,
    "conflicting_info": 1,
    "constrained": 7,
    "info_not_found": 2,
    "intra_document_reasoning": 14,
    "miscellaneous": 2,
    "project_related": 14,
    "semantic": 29,
}


def _copy_stage1_results(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for src in RESULTS_DIR.glob("*.json"):
        shutil.copy2(src, dest / src.name)
    first_build_src = RESULTS_DIR / "first-build"
    if first_build_src.is_dir():
        first_build_dest = dest / "first-build"
        first_build_dest.mkdir(parents=True, exist_ok=True)
        for src in first_build_src.glob("*.json"):
            shutil.copy2(src, first_build_dest / src.name)


def _make_answer_summary(
    variant: str,
    *,
    expand: bool,
    steps: bool,
    passages: int,
    question_count: int = 100,
    by_type: dict[str, int] | None = None,
    dataset_revision: str = "rev-1b",
    sample_hash: str = "sample-1b",
    sample_text_hash: str = "text-1b",
    prompt_sha256: str = "prompt-1b",
    context_limit: int = 16384,
    chat_model: str = "margin-gemma4",
    embedding_model: str = "nomic-embed-text",
    reranker_model: str = "ms-marco-MiniLM-L-12-v2",
    questions_mode: str = "unused",
    split: str = "heldout",
    partial: bool = False,
    plan_failures: int | None = None,
    invalid_citations: int = 0,
    p50_seconds: float = 25.0,
    p95_seconds: float = 42.0,
) -> dict[str, Any]:
    counts = dict(by_type if by_type is not None else _BY_TYPE)
    payload: dict[str, Any] = {
        "status": "complete",
        "question_count": question_count,
        "failed_count": 0,
        "mean_passage_chars": 16000.0 if not expand else 40000.0,
        "by_type": counts,
        "citations": {
            "answers_with_citations": 85,
            "expected_citations": 100,
            "expected_citation_rate": 0.72,
            "total_valid_citations": 140,
            "total_invalid_citations": invalid_citations,
        },
        "timing": {
            "mean_seconds": (p50_seconds + p95_seconds) / 2.0,
            "p50_seconds": p50_seconds,
            "p95_seconds": p95_seconds,
            "total_seconds": p50_seconds * question_count,
        },
        "tokens": {
            "mean_completion_tokens": 800.0,
            "mean_prompt_tokens": 4000.0 if not expand else 10000.0,
            "total_completion_tokens": 800 * question_count,
            "total_prompt_tokens": (4000 if not expand else 10000) * question_count,
        },
        "provenance": {
            "commit": "781c9440",
            "context_limit": context_limit,
            "dataset_revision": dataset_revision,
            "sample_hash": sample_hash,
            "sample_text_hash": sample_text_hash,
            "prompt_sha256": prompt_sha256,
            "provider_fingerprint": "prov-1b",
            "chat_provider_fingerprint": "chat-prov-1b",
            "models": {
                "chat": chat_model,
                "embedding": embedding_model,
                "reranker": reranker_model,
            },
            "settings": {
                "split": split,
                "variant": variant,
                "chunking": "chars-4000",
                "tokenizer": "whitespace",
                "passages": passages,
                "expand": expand,
                "steps": steps,
                "questions": questions_mode,
                "partial": partial,
                **({"prompt_tokens": 12500} if expand else {}),
            },
        },
    }
    if plan_failures is not None:
        payload["plan_failures"] = plan_failures
    return payload


def _make_variant_grade_stats(
    *,
    by_type: dict[str, int] | None = None,
    question_count: int = 100,
    graded_count: int = 99,
    failed_count: int = 1,
    correct_rate: float = 0.60,
    mean_completeness: float = 0.70,
    correct_refusals: int = 2,
    correct_refusal_rate: float | None = 1.0,
    wrong_refusals: int = 3,
    wrong_refusal_rate: float | None = 0.031,
) -> dict[str, Any]:
    counts = dict(by_type if by_type is not None else _BY_TYPE)
    type_stats: dict[str, Any] = {}
    for qtype, qcount in counts.items():
        gcount = max(0, qcount - (1 if qtype == "semantic" and failed_count else 0))
        type_stats[qtype] = {
            "question_count": qcount,
            "graded_count": gcount,
            "failed_count": qcount - gcount,
            "correct_rate": correct_rate,
            "mean_completeness": mean_completeness,
            "correct_refusal_rate": 1.0 if qtype == "info_not_found" else None,
            "correct_refusals": qcount if qtype == "info_not_found" else 0,
            "wrong_refusal_rate": 0.0 if qtype == "info_not_found" else 0.05,
            "wrong_refusals": 0 if qtype == "info_not_found" else 1,
        }
    return {
        "question_count": question_count,
        "graded_count": graded_count,
        "failed_count": failed_count,
        "correct_rate": correct_rate,
        "mean_completeness": mean_completeness,
        "correct_refusals": correct_refusals,
        "correct_refusal_rate": correct_refusal_rate,
        "wrong_refusals": wrong_refusals,
        "wrong_refusal_rate": wrong_refusal_rate,
        "by_type": type_stats,
    }


def _make_grades_summary(
    *,
    before_correct: float = 0.50,
    after_correct: float = 0.65,
    correct_ci: tuple[float, float, float] = (0.15, 0.05, 0.25),
    completeness_ci: tuple[float, float, float] = (0.08, 0.01, 0.15),
    wrong_refusal_ci: tuple[float, float, float] = (-0.02, -0.06, 0.02),
    paired_count: int = 99,
    before_variant: str = "stage1b-before",
    after_variant: str = "stage1b-after",
    by_type: dict[str, int] | None = None,
    question_count: int = 100,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prov: dict[str, Any] = {
        "before_variant": before_variant,
        "after_variant": after_variant,
        "before_fingerprint": "fp-before",
        "after_fingerprint": "fp-after",
        "judge_model": "openai/gpt-oss-120b",
        "judge_prompt_sha256": "judge-prompt",
        "judge_provider_fingerprint": "judge-prov",
        "seed": 20261227,
    }
    if extra_provenance:
        prov.update(extra_provenance)
    return {
        "status": "complete",
        "provenance": prov,
        "paired_differences": {
            "paired_count": paired_count,
            "correct": list(correct_ci),
            "completeness": list(completeness_ci),
            "wrong_refusal": list(wrong_refusal_ci),
        },
        "variants": {
            "stage1b-before": _make_variant_grade_stats(
                by_type=by_type,
                question_count=question_count,
                graded_count=99,
                failed_count=1,
                correct_rate=before_correct,
                mean_completeness=0.62,
                correct_refusals=1,
                correct_refusal_rate=0.5,
                wrong_refusals=6,
                wrong_refusal_rate=0.061,
            ),
            "stage1b-after": _make_variant_grade_stats(
                by_type=by_type,
                question_count=question_count,
                graded_count=100,
                failed_count=0,
                correct_rate=after_correct,
                mean_completeness=0.70,
                correct_refusals=2,
                correct_refusal_rate=1.0,
                wrong_refusals=4,
                wrong_refusal_rate=0.041,
            ),
        },
    }


def _write_stage1b_files(
    results_dir: Path,
    *,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    grades: dict[str, Any] | None = None,
) -> None:
    before_data = (
        before
        if before is not None
        else _make_answer_summary(
            "stage1b-before",
            expand=False,
            steps=False,
            passages=5,
            invalid_citations=2,
            p50_seconds=27.5,
            p95_seconds=44.6,
        )
    )
    after_data = (
        after
        if after is not None
        else _make_answer_summary(
            "stage1b-after",
            expand=True,
            steps=True,
            passages=8,
            plan_failures=1,
            invalid_citations=0,
            p50_seconds=43.1,
            p95_seconds=70.1,
        )
    )
    grades_data = grades if grades is not None else _make_grades_summary()
    grades_prov = grades_data.get("provenance")
    if isinstance(grades_prov, dict):
        if grades_prov.get("before_fingerprint") == "fp-before":
            grades_prov["before_fingerprint"] = fingerprint(before_data["provenance"])
        if grades_prov.get("after_fingerprint") == "fp-after":
            grades_prov["after_fingerprint"] = fingerprint(after_data["provenance"])

    (results_dir / "stage1b-before-answers.json").write_text(
        json.dumps(before_data, indent=2),
        encoding="utf-8",
    )
    (results_dir / "stage1b-after-answers.json").write_text(
        json.dumps(after_data, indent=2),
        encoding="utf-8",
    )
    (results_dir / "stage1b-before-vs-stage1b-after-grades.json").write_text(
        json.dumps(grades_data, indent=2),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "missing_name",
    [
        "stage1b-before-answers.json",
        "stage1b-after-answers.json",
        "stage1b-before-vs-stage1b-after-grades.json",
    ],
)
def test_stage1b_skipped_when_any_file_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing_name: str
) -> None:
    results_dir = tmp_path / "results"
    _copy_stage1_results(results_dir)
    _write_stage1b_files(results_dir)
    (results_dir / missing_name).unlink()
    out_dir = tmp_path / "out"

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=out_dir, manifest_path=MANIFEST_PATH
    )

    assert md_path.exists()
    assert json_path.exists()
    assert not (out_dir / "stage-1b.md").exists()
    assert not (out_dir / "stage-1b.json").exists()
    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    assert missing_name in captured[0]


def test_stage1b_report_generates_required_content(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_stage1_results(results_dir)
    _write_stage1b_files(results_dir)
    out_dir = tmp_path / "out"

    generate_report(results_dir=results_dir, out_dir=out_dir, manifest_path=MANIFEST_PATH)

    md_path = out_dir / "stage-1b.md"
    json_path = out_dir / "stage-1b.json"
    assert md_path.exists()
    assert json_path.exists()

    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    # Required metrics & explanations
    for term in (
        "stage1b-before",
        "stage1b-after",
        "99/100",
        "100/100",
        "0.500",
        "0.650",
        "+0.1500",
        "[+0.0500, +0.2500]",
        "clearly better",
        "0.620",
        "0.700",
        "answer generation only, not search or planning",
        "27.5",
        "44.6",
        "43.1",
        "70.1",
        "small question-type groups",
        "show nothing alone",
        "100 separate tuning questions",
        "private judge",
        "not published",
        "stronger answering model",
        "memory",
        "used once",
        "54.5%",
        "margin-gemma4",
        "20,000",
        "openai/gpt-oss-120b",
        "48 of 50",
        "not these",
        "private judge also graded these answers",
        "changed no decision",
        "12,500-token prompt budget",
    ):
        assert term.lower() in md.lower(), f"Missing term in stage-1b.md: {term!r}"

    # Invalid citations, failed plans, failed grades
    assert payload["before"]["citations"]["total_invalid_citations"] == 2
    assert payload["after"]["citations"]["total_invalid_citations"] == 0
    assert payload["after"]["plan_failures"] == 1
    assert payload["grades"]["variants"]["stage1b-before"]["failed_count"] == 1
    assert payload["grades"]["variants"]["stage1b-after"]["failed_count"] == 0
    assert payload["verdict"] == "clearly better"


@pytest.mark.parametrize(
    ("ci", "expected_verdict"),
    [
        ((0.12, 0.03, 0.21), "clearly better"),
        ((-0.12, -0.21, -0.03), "clearly worse"),
        ((0.02, -0.05, 0.09), "could be chance"),
    ],
)
def test_stage1b_verdict_wordings(
    tmp_path: Path, ci: tuple[float, float, float], expected_verdict: str
) -> None:
    results_dir = tmp_path / "results"
    _copy_stage1_results(results_dir)
    _write_stage1b_files(
        results_dir,
        grades=_make_grades_summary(correct_ci=ci),
    )
    out_dir = tmp_path / "out"

    generate_report(results_dir=results_dir, out_dir=out_dir, manifest_path=MANIFEST_PATH)

    md = (out_dir / "stage-1b.md").read_text(encoding="utf-8")
    payload = json.loads((out_dir / "stage-1b.json").read_text(encoding="utf-8"))
    assert expected_verdict in md.lower()
    assert payload["verdict"] == expected_verdict


@pytest.mark.parametrize(
    ("mutate_target", "kwargs"),
    [
        ("after", {"question_count": 90}),
        ("after", {"by_type": {**_BY_TYPE, "basic": 29, "semantic": 30}}),
        ("after", {"questions_mode": "first"}),
        ("after", {"dataset_revision": "other-rev"}),
        ("after", {"sample_hash": "other-sample"}),
        ("after", {"sample_text_hash": "other-text"}),
        ("after", {"prompt_sha256": "other-prompt"}),
        ("after", {"context_limit": 8192}),
        ("after", {"chat_model": "other-chat"}),
        ("after", {"embedding_model": "other-embed"}),
        ("after", {"reranker_model": "other-rerank"}),
        ("after", {"partial": True}),
        ("after", {"split": "tuning"}),
        ("grades", {"question_count": 90}),
        ("grades", {"by_type": {**_BY_TYPE, "basic": 29, "semantic": 30}}),
        ("grades", {"before_variant": "baseline"}),
        ("grades", {"extra_provenance": {"dataset_revision": "other-rev"}}),
        ("grades", {"extra_provenance": {"prompt_sha256": "other-prompt"}}),
        ("grades", {"extra_provenance": {"models": {"chat": "other-chat"}}}),
        ("grades", {"extra_provenance": {"before_fingerprint": "wrong-fp"}}),
        ("grades", {"extra_provenance": {"after_fingerprint": "wrong-fp"}}),
        ("grades", {"extra_provenance": {"before_fingerprint": None}}),
        ("grades", {"extra_provenance": {"after_fingerprint": ""}}),
        ("before", {"expand": True}),
        ("before", {"steps": True}),
        ("before", {"passages": 8}),
        ("after", {"expand": False}),
        ("after", {"steps": False}),
        ("after", {"passages": 5}),
        ("after", {"plan_failures": None}),
        ("both_questions_first", {}),
        ("both_90_questions", {}),
    ],
)
def test_stage1b_refuses_mismatched_inputs(
    tmp_path: Path, mutate_target: str, kwargs: dict[str, Any]
) -> None:
    results_dir = tmp_path / "results"
    _copy_stage1_results(results_dir)
    if mutate_target == "before":
        before_kwargs: dict[str, Any] = {
            "expand": False,
            "steps": False,
            "passages": 5,
            **kwargs,
        }
        _write_stage1b_files(
            results_dir,
            before=_make_answer_summary("stage1b-before", **before_kwargs),
        )
    elif mutate_target == "after":
        after_kwargs: dict[str, Any] = {
            "expand": True,
            "steps": True,
            "passages": 8,
            "plan_failures": 0,
            **kwargs,
        }
        _write_stage1b_files(
            results_dir,
            after=_make_answer_summary("stage1b-after", **after_kwargs),
        )
    elif mutate_target == "both_questions_first":
        _write_stage1b_files(
            results_dir,
            before=_make_answer_summary(
                "stage1b-before",
                expand=False,
                steps=False,
                passages=5,
                questions_mode="first",
            ),
            after=_make_answer_summary(
                "stage1b-after",
                expand=True,
                steps=True,
                passages=8,
                plan_failures=0,
                questions_mode="first",
            ),
        )
    elif mutate_target == "both_90_questions":
        counts_90 = {**_BY_TYPE, "basic": 20}
        _write_stage1b_files(
            results_dir,
            before=_make_answer_summary(
                "stage1b-before",
                expand=False,
                steps=False,
                passages=5,
                question_count=90,
                by_type=counts_90,
            ),
            after=_make_answer_summary(
                "stage1b-after",
                expand=True,
                steps=True,
                passages=8,
                plan_failures=0,
                question_count=90,
                by_type=counts_90,
            ),
            grades=_make_grades_summary(question_count=90, by_type=counts_90),
        )
    else:
        _write_stage1b_files(results_dir, grades=_make_grades_summary(**kwargs))

    with pytest.raises(ValueError):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )


def test_stage1b_renders_recorded_prompt_budget(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_stage1_results(results_dir)
    after = _make_answer_summary(
        "stage1b-after", expand=True, steps=True, passages=8, plan_failures=0
    )
    after["provenance"]["settings"]["prompt_tokens"] = 8000
    _write_stage1b_files(results_dir, after=after)
    out_dir = tmp_path / "out"

    generate_report(results_dir=results_dir, out_dir=out_dir, manifest_path=MANIFEST_PATH)

    md = (out_dir / "stage-1b.md").read_text(encoding="utf-8")
    assert "8,000-token prompt budget" in md
    assert "12,500-token prompt budget" not in md


def test_stage1_committed_answers_match_grades_fingerprints() -> None:
    before = json.loads((RESULTS_DIR / "baseline-answers.json").read_text(encoding="utf-8"))
    after = json.loads((RESULTS_DIR / "final-answers.json").read_text(encoding="utf-8"))
    grades = json.loads((RESULTS_DIR / "baseline-vs-final-grades.json").read_text(encoding="utf-8"))

    assert fingerprint(before["provenance"]) == grades["provenance"]["before_fingerprint"]
    assert fingerprint(after["provenance"]) == grades["provenance"]["after_fingerprint"]
