from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from evals.report.build import generate_report
from evals.report.expected_files import EXPECTED_RESULT_FILES
from evals.report.tuning import describe_interval
from evals.results import RESULTS_DIR
from margin.services.search.config import RetrievalConfig

DOCS_EVAL_DIR = Path(__file__).resolve().parents[3] / "docs" / "evaluation"
MANIFEST_PATH = Path(__file__).resolve().parents[3] / "evals" / "manifest.json"


def _copy_committed_results(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for src in RESULTS_DIR.glob("*.json"):
        shutil.copy2(src, dest / src.name)
    first_build_src = RESULTS_DIR / "first-build"
    if first_build_src.is_dir():
        first_build_dest = dest / "first-build"
        first_build_dest.mkdir(parents=True, exist_ok=True)
        for src in first_build_src.glob("*.json"):
            shutil.copy2(src, first_build_dest / src.name)


@pytest.mark.parametrize(
    ("diff", "low", "high", "higher_is_better", "expected"),
    [
        (0.012, -0.010, 0.035, True, "no clear improvement"),
        (0.0, -0.020, 0.020, True, "no clear improvement"),
        (-0.008, -0.030, 0.012, True, "no clear change"),
        (-0.045, -0.080, -0.010, True, "clear drop"),
        (0.040, 0.010, 0.070, True, "clear improvement"),
        (0.050, 0.010, 0.090, False, "clear regression"),
        (-0.050, -0.090, -0.010, False, "clear improvement"),
        (0.010, -0.020, 0.040, False, "no clear change"),
        (-0.010, -0.040, 0.020, False, "no clear improvement"),
    ],
)
def test_interval_wording_rules(
    diff: float, low: float, high: float, higher_is_better: bool, expected: str
) -> None:
    assert describe_interval(diff, low, high, higher_is_better=higher_is_better) == expected


def test_report_handles_missing_pending_files_and_required_sections(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    out_dir = tmp_path / "out"

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=out_dir, manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    # Sample-size caveat
    assert "20,000" in md and "500,000" in md and "leaderboard" in md.lower()
    assert "20,000" in payload["caveat"]

    # Plain-language summary at the top
    assert "## Summary" in md
    baseline = RetrievalConfig.baseline()
    assert f"{baseline.chunking} + {baseline.tokenizer}" in md
    assert (
        "Across both index builds, clear held-out search gains held for: recall@5, recall@25" in md
    )

    # Missing pending measurements say "not measured yet"
    assert "not measured yet" in md.lower()
    assert payload["heldout"]["final"]["status"] == "complete"
    assert payload["heldout"]["first_build"]["final"]["status"] == "complete"
    assert payload["answers"]["baseline"]["status"] == "complete"
    assert payload["answers"]["final_p5"]["status"] == "complete"
    assert payload["answers"]["final"]["status"] == "complete"
    assert len(payload["tuning_answers"]) == 3
    assert payload["grades"]["status"] == "complete"
    assert payload["agreement"]["status"] == "complete"

    # Separate tuning vs held-out sections, plus held-out by-setup and by-type tables
    assert "## Tuning Results" in md
    assert "### Tuning Paired Differences vs Baseline" in md
    assert "## Held-Out Results" in md
    assert "### Held-Out Scores by Retrieval Setup (Build 2)" in md
    assert len(payload["heldout"]["setup_rows"]) == 8
    for setup_name in ("keyword", "dense", "hybrid", "hybrid-rerank"):
        assert f"baseline-heldout ({setup_name})" in md
        assert f"final-heldout ({setup_name})" in md
    assert "### Held-Out Scores by Question Type — Baseline (`baseline-heldout`, Build 2)" in md
    assert "noisy" in md.lower()

    # Required content: honest 5-step rule, both builds, rebuild variance, answers, speed, pricing
    for term in (
        "Recall@5 not falling by more than 0.01",
        "at least as many held-out answers right as the baseline",
        "private judge (Codex)",
        "held-out questions had been looked at once",
        "public grades are reported below",
        "see answer-grade section below",
        "exceeded a SQLite limit",
        "remained the default at the end of Stage 1",
        "public held-out test has not run yet",
        "tokens256-tuning",
        "tokens384-tuning",
        "normalized-tuning",
        "tokens384-normalized-tuning",
        "first-build/baseline-tuning",
        "second-build/baseline-tuning",
        "first-build/baseline-heldout",
        "second-build/baseline-heldout",
        "Build 1: baseline-heldout",
        "Build 2: baseline-heldout",
        "Clear in Both Builds?",
        "Gains that stay clear in both builds: `recall@5`, `recall@25`",
        "`recall@5` only narrowly excludes zero in Build 2",
        "matches the 5-passage answer runs only",
        "cover the choice of questions, not rebuild variation",
        "within rebuild variation",
        "Apple M2 Pro",
        "Keyword Index Reused",
        "Embedding (ms)",
        "only comparable between runs with the same keyword-index reuse setting",
        "With identical settings",
        "2026-12-28",
        "text-embedding-3-small",
        "gpt-4o-mini",
        "deprecated",
        "openai/gpt-oss-120b on Groq",
        "These runs cost $0",
        "another model's tokenizer",
        "only if a summary file records embedding tokens",
        "4 repeated document IDs",
        "Baseline (5p)",
        "Final 5p",
        "Final 12p",
        "Baseline tuning (5p)",
        "Normalized tuning (5p)",
        "Tokens-384 + normalized tuning (12p)",
        "was never answered on held-out questions",
    ):
        assert term in md

    # baseline-cached-tuning has identical search settings to baseline-tuning:
    # it must not appear in tuning changes or the tuning interval table.
    assert all(row["name"] != "baseline-cached-tuning" for row in payload["tuning"])
    tuning_section = md.split("## Selection Rule and All Tried Changes")[1].split(
        "## Chroma Approximate Index Variance"
    )[0]
    assert "baseline-cached-tuning" not in tuning_section
    assert "**[kept]**" not in md
    assert "(clear improvement)" not in md.split("## Held-Out Results")[0]


def test_report_pending_grade_wording_when_grades_file_missing(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    (results_dir / "baseline-vs-final-grades.json").unlink()
    (results_dir / "baseline-vs-final-agreement.json").unlink()

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["grades"]["status"] == "not measured yet"
    assert payload["agreement"]["status"] == "not measured yet"
    assert "public answer grades are pending" in payload["summary"]["heldout_status"]
    assert "public grades are pending" in payload["selection_rule"]
    assert "public grades are pending" in md


def test_report_refuses_file_from_wrong_build(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    # Putting a first-build search file (no passage_recall@5) into second-build must fail.
    shutil.copy2(
        results_dir / "first-build" / "final-heldout.json",
        results_dir / "final-heldout.json",
    )
    with pytest.raises(ValueError, match="passage_recall@5"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )

    # Putting a second-build search file (has passage_recall@5) into first-build must also fail.
    results_dir2 = tmp_path / "results2"
    _copy_committed_results(results_dir2)
    shutil.copy2(
        results_dir2 / "final-heldout.json",
        results_dir2 / "first-build" / "final-heldout.json",
    )
    with pytest.raises(ValueError, match="passage_recall@5"):
        generate_report(
            results_dir=results_dir2, out_dir=tmp_path / "out2", manifest_path=MANIFEST_PATH
        )


def test_report_refuses_wrong_passages_setting(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    # Putting the 5-passage first-build final-answers.json into second-build (expects 12) must fail.
    shutil.copy2(
        results_dir / "first-build" / "final-answers.json",
        results_dir / "final-answers.json",
    )
    with pytest.raises(ValueError, match="passages"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )

    # Putting the 12-passage second-build final-answers.json into first-build (expects 5) must fail.
    results_dir2 = tmp_path / "results2"
    _copy_committed_results(results_dir2)
    shutil.copy2(
        results_dir2 / "final-answers.json",
        results_dir2 / "first-build" / "final-answers.json",
    )
    with pytest.raises(ValueError, match="passages"):
        generate_report(
            results_dir=results_dir2, out_dir=tmp_path / "out2", manifest_path=MANIFEST_PATH
        )


def test_report_refuses_wrong_build_comparison_even_without_side_summaries(
    tmp_path: Path,
) -> None:
    # Direction 1: first-build comparison placed into second-build with side summaries missing.
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    (results_dir / "baseline-heldout.json").unlink()
    (results_dir / "final-heldout.json").unlink()
    shutil.copy2(
        results_dir / "first-build" / "baseline-vs-final-heldout.json",
        results_dir / "baseline-vs-final-heldout.json",
    )
    with pytest.raises(ValueError, match="passage_recall@5"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )

    # Direction 2: second-build comparison placed into first-build with side summaries missing.
    results_dir2 = tmp_path / "results2"
    _copy_committed_results(results_dir2)
    (results_dir2 / "first-build" / "baseline-heldout.json").unlink()
    (results_dir2 / "first-build" / "final-heldout.json").unlink()
    shutil.copy2(
        results_dir2 / "baseline-vs-final-heldout.json",
        results_dir2 / "first-build" / "baseline-vs-final-heldout.json",
    )
    with pytest.raises(ValueError, match="passage_recall@5"):
        generate_report(
            results_dir=results_dir2, out_dir=tmp_path / "out2", manifest_path=MANIFEST_PATH
        )


def test_changed_heldout_interval_updates_summary_wording(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    comp_path = results_dir / "baseline-vs-final-heldout.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    metrics = comp["setups"]["hybrid-rerank"]["metrics"]
    metrics["ndcg@10"] = {"mean_diff": 0.050, "ci_low": 0.015, "ci_high": 0.085}
    metrics["recall@5"] = {"mean_diff": 0.020, "ci_low": -0.010, "ci_high": 0.050}
    comp_path.write_text(json.dumps(comp), encoding="utf-8")

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    status = payload["summary"]["heldout_status"]

    assert payload["heldout"]["consistent_clear_improvements"] == ["recall@25", "ndcg@10"]
    assert "recall@25, ndcg@10" in status
    assert "ndcg@10" not in status.split("(", 1)[1].lower()
    assert "recall@5" in status.split("(", 1)[1].lower()
    assert "recall@5" not in status.split("(")[0]
    assert "recall@25, ndcg@10" in md.split("## Selection Rule")[0]


def test_changed_comparison_numbers_change_report_wording(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)

    # Remove one comparison file -> must print "interval not measured yet"
    (results_dir / "baseline-vs-tokens256-tuning.json").unlink()

    # Change normalized-tuning nDCG@10 interval to a clear improvement
    norm_cmp_path = results_dir / "baseline-vs-normalized-tuning.json"
    norm_cmp = json.loads(norm_cmp_path.read_text())
    norm_cmp["setups"]["hybrid-rerank"]["metrics"]["ndcg@10"] = {
        "mean_diff": 0.050,
        "ci_low": 0.020,
        "ci_high": 0.080,
    }
    norm_cmp_path.write_text(json.dumps(norm_cmp))

    md_path, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    assert "interval not measured yet" in md
    norm_line = next(line for line in md.splitlines() if line.startswith("- `normalized-tuning`"))
    assert "nDCG@10 +0.0500 [+0.0200, +0.0800] (clear improvement)" in norm_line


def test_report_renders_realistic_grades_and_agreement_tables(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)

    baseline_heldout = json.loads((results_dir / "baseline-heldout.json").read_text())
    final_heldout = json.loads(json.dumps(baseline_heldout))
    final_heldout["provenance"]["settings"]["variant"] = "final"
    final_heldout["provenance"]["settings"]["chunking"] = "tokens-384"
    final_heldout["provenance"]["settings"]["tokenizer"] = "normalized"
    (results_dir / "final-heldout.json").write_text(json.dumps(final_heldout))

    from evals.identity import fingerprint

    compare_payload: dict[str, Any] = {
        "status": "complete",
        "split": "heldout",
        "before": "baseline",
        "after": "final",
        "question_count": 282,
        "before_provenance": {
            **baseline_heldout["provenance"],
            "fingerprint": fingerprint(baseline_heldout["provenance"]),
        },
        "after_provenance": {
            **final_heldout["provenance"],
            "fingerprint": fingerprint(final_heldout["provenance"]),
        },
        "setups": {
            "hybrid-rerank": {
                "question_count": 282,
                "metrics": {
                    "recall@5": {"mean_diff": 0.01, "ci_low": -0.02, "ci_high": 0.04},
                    "recall@25": {"mean_diff": -0.01, "ci_low": -0.03, "ci_high": 0.01},
                    "mrr@10": {"mean_diff": -0.05, "ci_low": -0.08, "ci_high": -0.02},
                    "ndcg@10": {"mean_diff": 0.04, "ci_low": 0.01, "ci_high": 0.07},
                    "passage_recall@5": {"mean_diff": 0.0, "ci_low": -0.02, "ci_high": 0.02},
                },
            }
        },
    }
    (results_dir / "baseline-vs-final-heldout.json").write_text(json.dumps(compare_payload))

    grades_payload = {
        "status": "complete",
        "provenance": {"judge_model": "openai/gpt-oss-120b"},
        "variants": {
            "baseline": {
                "question_count": 100,
                "graded_count": 99,
                "failed_count": 1,
                "correct_rate": 0.72,
                "mean_completeness": 0.78,
                "correct_refusal_rate": 0.85,
                "wrong_refusal_rate": 0.04,
            },
            "final": {
                "question_count": 100,
                "graded_count": 100,
                "failed_count": 0,
                "correct_rate": 0.76,
                "mean_completeness": 0.81,
                "correct_refusal_rate": 0.90,
                "wrong_refusal_rate": 0.03,
            },
        },
        "paired_differences": {
            "paired_count": 99,
            "correct": [0.04, -0.02, 0.10],
            "completeness": [0.03, 0.01, 0.05],
            "wrong_refusal": [-0.01, -0.04, 0.02],
        },
    }
    (results_dir / "baseline-vs-final-grades.json").write_text(json.dumps(grades_payload))

    agreement_payload = {
        "status": "complete",
        "grades_fingerprint": "fp123",
        "judge_model": "openai/gpt-oss-120b",
        "count": 50,
        "correct": {"agreement_rate": 0.92, "cohens_kappa": 0.81},
        "declined": {"agreement_rate": 0.96, "cohens_kappa": 0.88},
    }
    (results_dir / "baseline-vs-final-agreement.json").write_text(json.dumps(agreement_payload))

    md_path, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    assert "### Blinded Judge Grades" in md
    assert (
        "| Variant | Graded | Correct | Completeness | Correct Refusals "
        "| Wrong Refusals | Failed Grades |" in md
    )
    assert "| baseline | 99/100 | 0.720 | 0.780 | 0.850 | 0.040 | 1 |" in md
    assert "| final | 100/100 | 0.760 | 0.810 | 0.900 | 0.030 | 0 |" in md
    assert (
        "| correct | higher is better | +0.0400 | [-0.0200, +0.1000] | no clear improvement |" in md
    )
    assert (
        "| completeness | higher is better | +0.0300 | [+0.0100, +0.0500] | clear improvement |"
        in md
    )
    assert (
        "| wrong_refusal | lower is better | -0.0100 | [-0.0400, +0.0200] | no clear improvement |"
        in md
    )
    assert "### Human Agreement" in md
    assert "| Correct | 0.920 | 0.810 |" in md
    assert "| Declined | 0.960 | 0.880 |" in md


@pytest.mark.parametrize("direction", ["positive", "negative"])
def test_grades_table_states_direction_and_both_outcomes_for_all_metrics(
    tmp_path: Path, direction: str
) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    sign = 1.0 if direction == "positive" else -1.0
    grades_payload = {
        "status": "complete",
        "provenance": {"judge_model": "openai/gpt-oss-120b"},
        "variants": {
            "baseline": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
                "mean_completeness": 0.5,
                "correct_refusal_rate": 0.5,
                "wrong_refusal_rate": 0.2,
            },
            "final": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
                "mean_completeness": 0.5,
                "correct_refusal_rate": 0.5,
                "wrong_refusal_rate": 0.2,
            },
        },
        "paired_differences": {
            "paired_count": 10,
            "correct": [
                0.10 * sign,
                0.05 * sign if sign > 0 else -0.15,
                0.15 if sign > 0 else -0.05,
            ],
            "completeness": [
                0.10 * sign,
                0.05 * sign if sign > 0 else -0.15,
                0.15 if sign > 0 else -0.05,
            ],
            "wrong_refusal": [
                0.10 * sign,
                0.05 * sign if sign > 0 else -0.15,
                0.15 if sign > 0 else -0.05,
            ],
        },
    }
    (results_dir / "baseline-vs-final-grades.json").write_text(json.dumps(grades_payload))

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    diffs = payload["grades"]["paired_differences"]

    assert "higher is better" in md
    assert "lower is better" in md
    if direction == "positive":
        assert diffs["correct"]["interpretation"] == "clear improvement"
        assert diffs["completeness"]["interpretation"] == "clear improvement"
        assert diffs["wrong_refusal"]["interpretation"] == "clear regression"
    else:
        assert diffs["correct"]["interpretation"] == "clear drop"
        assert diffs["completeness"]["interpretation"] == "clear drop"
        assert diffs["wrong_refusal"]["interpretation"] == "clear improvement"


@pytest.mark.parametrize("bad_status", ["invalid", "partial"])
def test_report_refuses_invalid_or_partial_summary(tmp_path: Path, bad_status: str) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    bad = json.loads((results_dir / "baseline-tuning.json").read_text())
    bad["status"] = bad_status
    (results_dir / "baseline-tuning.json").write_text(json.dumps(bad))

    with pytest.raises(ValueError):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )


def test_report_refuses_mismatched_before_after_models(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    final_heldout = json.loads((results_dir / "baseline-heldout.json").read_text())
    final_heldout["provenance"]["settings"]["variant"] = "final"
    final_heldout["provenance"]["models"]["embedding"] = "text-embedding-3-small"
    (results_dir / "final-heldout.json").write_text(json.dumps(final_heldout))

    with pytest.raises(ValueError):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )


def test_report_is_byte_deterministic(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)

    md1, json1 = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out1", manifest_path=MANIFEST_PATH
    )
    md2, json2 = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out2", manifest_path=MANIFEST_PATH
    )
    assert md1.read_bytes() == md2.read_bytes()
    assert json1.read_bytes() == json2.read_bytes()


def test_report_renders_answer_tokens_and_price_not_set(tmp_path: Path, monkeypatch) -> None:
    from evals.report import pricing

    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    baseline_heldout = json.loads((results_dir / "baseline-heldout.json").read_text())
    answers_payload = {
        "status": "complete",
        "question_count": 100,
        "provenance": {
            "dataset_revision": baseline_heldout["provenance"]["dataset_revision"],
            "sample_hash": baseline_heldout["provenance"]["sample_hash"],
            "models": {"chat": "gemma4", "embedding": "nomic-embed-text"},
            "settings": {
                "split": "heldout",
                "variant": "baseline",
                "chunking": "chars-4000",
                "tokenizer": "whitespace",
            },
        },
        "tokens": {
            "total_prompt_tokens": 120000,
            "total_completion_tokens": 15000,
            "mean_prompt_tokens": 1200.0,
            "mean_completion_tokens": 150.0,
        },
    }
    (results_dir / "final-answers.json").unlink(missing_ok=True)
    (results_dir / "first-build" / "final-answers.json").unlink(missing_ok=True)
    (results_dir / "baseline-vs-final-grades.json").unlink(missing_ok=True)
    (results_dir / "baseline-answers.json").write_text(json.dumps(answers_payload))

    for role in ("embedding", "answer", "judge"):
        monkeypatch.setitem(
            pricing.EQUIVALENT_PRICES_USD_PER_1M,
            role,
            {
                **pricing.EQUIVALENT_PRICES_USD_PER_1M[role],
                "input_per_1m": None,
                "output_per_1m": None,
            },
        )

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["answers"]["baseline"]["model"] == "gemma4"
    assert payload["answers"]["baseline"]["passages"] == 5
    assert "120000 / 1200.0" in md
    assert payload["answers"]["baseline"]["tokens"]["total_completion_tokens"] == 15000
    assert "Equivalent paid-API rates" in md
    assert "price not set" in md
    assert payload["answers"]["baseline"]["equivalent_paid_cost_display"] == "price not set"

    # Every other rate set, 0 answer completion tokens, no grades -> configured
    for role, rates in (
        ("embedding", {"input_per_1m": 0.02, "output_per_1m": None}),
        ("answer", {"input_per_1m": 0.15, "output_per_1m": None}),
        ("judge", {"input_per_1m": 0.15, "output_per_1m": None}),
    ):
        monkeypatch.setitem(
            pricing.EQUIVALENT_PRICES_USD_PER_1M,
            role,
            {**pricing.EQUIVALENT_PRICES_USD_PER_1M[role], **rates},
        )

    zero_out = json.loads(json.dumps(answers_payload))
    zero_out["tokens"]["total_completion_tokens"] = 0
    zero_out["tokens"]["mean_completion_tokens"] = 0.0
    (results_dir / "baseline-answers.json").write_text(json.dumps(zero_out))
    md_zero, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out_zero", manifest_path=MANIFEST_PATH
    )
    assert "status: configured" in md_zero.read_text(encoding="utf-8")

    # Nonzero answer completion tokens with answer output_per_1m=None -> price not set
    (results_dir / "baseline-answers.json").write_text(json.dumps(answers_payload))
    md_ans_missing, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out_ans", manifest_path=MANIFEST_PATH
    )
    assert "status: price not set" in md_ans_missing.read_text(encoding="utf-8")

    # Answer output set, grades present, judge output_per_1m=None -> price not set
    monkeypatch.setitem(
        pricing.EQUIVALENT_PRICES_USD_PER_1M,
        "answer",
        {"input_per_1m": 0.15, "output_per_1m": 0.60},
    )
    grades_payload = {
        "status": "complete",
        "provenance": {"judge_model": "openai/gpt-oss-120b"},
        "variants": {
            "baseline": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
            },
            "final": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
            },
        },
    }
    (results_dir / "baseline-vs-final-grades.json").write_text(json.dumps(grades_payload))
    md_judge_missing, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out_judge", manifest_path=MANIFEST_PATH
    )
    assert "status: price not set" in md_judge_missing.read_text(encoding="utf-8")

    # Judge output_per_1m also set -> configured
    monkeypatch.setitem(
        pricing.EQUIVALENT_PRICES_USD_PER_1M,
        "judge",
        {"input_per_1m": 0.15, "output_per_1m": 0.60},
    )
    md_all_set, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out_all", manifest_path=MANIFEST_PATH
    )
    assert "status: configured" in md_all_set.read_text(encoding="utf-8")

    # Wrong passages=10 for baseline-answers (expects 5) is refused; split="tuning" is refused
    p10_ans = json.loads(json.dumps(answers_payload))
    p10_ans["provenance"]["settings"]["passages"] = 10
    (results_dir / "baseline-answers.json").write_text(json.dumps(p10_ans))
    with pytest.raises(ValueError, match="passages"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out_p10", manifest_path=MANIFEST_PATH
        )

    tune_ans = json.loads(json.dumps(answers_payload))
    tune_ans["provenance"]["settings"]["split"] = "tuning"
    (results_dir / "baseline-answers.json").write_text(json.dumps(tune_ans))
    with pytest.raises(ValueError, match="split"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out_tune", manifest_path=MANIFEST_PATH
        )


def test_within_rebuild_variation_and_unknown_commit_reported(tmp_path: Path) -> None:
    from evals.identity import fingerprint

    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)

    base_heldout = json.loads((results_dir / "baseline-heldout.json").read_text())
    final_heldout = json.loads(json.dumps(base_heldout))
    final_heldout["provenance"]["settings"]["variant"] = "final"
    final_heldout["provenance"]["settings"]["chunking"] = "tokens-384"
    final_heldout["provenance"]["settings"]["tokenizer"] = "normalized"
    final_heldout["provenance"]["commit"] = "0000000unknown"
    (results_dir / "final-heldout.json").write_text(json.dumps(final_heldout))

    before_prov = {
        **base_heldout["provenance"],
        "fingerprint": fingerprint(base_heldout["provenance"]),
    }
    after_prov = {
        **final_heldout["provenance"],
        "fingerprint": fingerprint(final_heldout["provenance"]),
    }

    # Difference smaller than rebuild variation (+0.0010 <= ~0.0022) even though CI > 0
    compare_payload: dict[str, Any] = {
        "status": "complete",
        "split": "heldout",
        "before": "baseline",
        "after": "final",
        "question_count": 282,
        "before_provenance": before_prov,
        "after_provenance": after_prov,
        "setups": {
            "hybrid-rerank": {
                "question_count": 282,
                "metrics": {
                    "recall@5": {"mean_diff": 0.02, "ci_low": -0.01, "ci_high": 0.05},
                    "recall@25": {"mean_diff": -0.01, "ci_low": -0.03, "ci_high": 0.01},
                    "mrr@10": {"mean_diff": -0.05, "ci_low": -0.08, "ci_high": -0.02},
                    "ndcg@10": {"mean_diff": 0.0010, "ci_low": 0.0001, "ci_high": 0.0019},
                    "passage_recall@5": {"mean_diff": 0.0, "ci_low": -0.02, "ci_high": 0.02},
                },
            }
        },
    }
    (results_dir / "baseline-vs-final-heldout.json").write_text(json.dumps(compare_payload))

    md_path, json_path = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["heldout"]["paired_comparison"]["metrics"]["ndcg@10"]["interpretation"] == (
        "within rebuild variation"
    )
    assert "(within rebuild variation)" in md
    assert "| final-heldout | heldout | Apple M2 Pro (16 GB) | unknown |" in md


@pytest.mark.parametrize("missing_name", EXPECTED_RESULT_FILES)
def test_report_handles_deleting_each_expected_file_one_at_a_time(
    tmp_path: Path, missing_name: str
) -> None:
    from evals.report.expected_files import SPECS_BY_NAME

    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    target = results_dir / f"{missing_name}.json"
    if target.exists():
        target.unlink()

    md_path, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    lines_for_file = [
        line
        for line in md.splitlines()
        if missing_name in line and "not measured yet" in line.lower()
    ]
    assert lines_for_file, f"Expected a 'not measured yet' line mentioning {missing_name}"
    if SPECS_BY_NAME[missing_name].kind == "search":
        speed_section = md.split("## Speed per Step")[1].split("## Held-Out Answers")[0]
        assert any(
            line.startswith(f"| {missing_name} |") and "not measured yet" in line
            for line in speed_section.splitlines()
        )


@pytest.mark.parametrize(
    "comp_name",
    [
        "baseline-vs-normalized-tuning",
        "baseline-vs-tokens256-tuning",
        "baseline-vs-tokens384-tuning",
        "baseline-vs-tokens384-normalized-tuning",
    ],
)
def test_report_handles_deleting_each_tuning_comparison_file(
    tmp_path: Path, comp_name: str
) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    (results_dir / f"{comp_name}.json").unlink()

    md_path, _ = generate_report(
        results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
    )
    md = md_path.read_text(encoding="utf-8")
    if comp_name == "baseline-vs-baseline-cached-tuning":
        variance_section = md.split("## Chroma Approximate Index Variance")[1].split(
            "## Dataset Repeated Document IDs"
        )[0]
        assert f"`{comp_name}`: not measured yet." in variance_section
    else:
        interval_section = md.split("### Tuning Paired Differences vs Baseline")[1].split(
            "## Chroma Approximate Index Variance"
        )[0]
        assert f"interval not measured yet (`{comp_name}`)" in interval_section


def _required_field_paths(
    model_cls: type[Any], sample: dict[str, Any], prefix: str = ""
) -> list[str]:
    from typing import get_args, get_origin

    from pydantic import BaseModel

    paths: list[str] = []
    for name, field_info in model_cls.model_fields.items():
        if not field_info.is_required():
            continue
        key = field_info.alias or name
        path = f"{prefix}.{key}" if prefix else key
        paths.append(path)
        val = sample.get(key)
        ann = field_info.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel) and isinstance(val, dict):
            paths.extend(_required_field_paths(ann, val, path))
        elif get_origin(ann) is dict and isinstance(val, dict) and val:
            val_type = get_args(ann)[1]
            first_key = next(iter(val))
            if (
                isinstance(val_type, type)
                and issubclass(val_type, BaseModel)
                and isinstance(val[first_key], dict)
            ):
                paths.extend(_required_field_paths(val_type, val[first_key], f"{path}.{first_key}"))
    return paths


def _del_nested(obj: dict[str, Any], path: str) -> None:
    parts = path.split(".")
    cur: Any = obj
    for part in parts[:-1]:
        cur = cur[part]
    del cur[parts[-1]]


def test_report_refuses_removing_any_required_field_across_all_five_schemas(
    tmp_path: Path,
) -> None:
    from evals.report.schemas import (
        AgreementSummary,
        AnswerSummary,
        CompareSummary,
        GradesSummary,
        SearchSummary,
    )

    base_results = tmp_path / "base"
    _copy_committed_results(base_results)
    bh = json.loads((base_results / "baseline-heldout.json").read_text())

    samples: list[tuple[str, type[Any], dict[str, Any]]] = [
        (
            "normalized-tuning.json",
            SearchSummary,
            json.loads((base_results / "normalized-tuning.json").read_text()),
        ),
        (
            "baseline-vs-normalized-tuning.json",
            CompareSummary,
            json.loads((base_results / "baseline-vs-normalized-tuning.json").read_text()),
        ),
        (
            "baseline-answers.json",
            AnswerSummary,
            {
                "status": "complete",
                "question_count": 100,
                "provenance": {
                    "dataset_revision": bh["provenance"]["dataset_revision"],
                    "sample_hash": bh["provenance"]["sample_hash"],
                    "models": {"chat": "gemma4", "embedding": "nomic-embed-text"},
                    "settings": {
                        "split": "heldout",
                        "variant": "baseline",
                        "chunking": "chars-4000",
                        "tokenizer": "whitespace",
                    },
                },
                "tokens": {
                    "total_prompt_tokens": 100,
                    "total_completion_tokens": 10,
                    "mean_prompt_tokens": 1.0,
                    "mean_completion_tokens": 0.1,
                },
            },
        ),
        (
            "baseline-vs-final-grades.json",
            GradesSummary,
            {
                "status": "complete",
                "provenance": {"judge_model": "openai/gpt-oss-120b"},
                "variants": {
                    "baseline": {
                        "question_count": 10,
                        "graded_count": 10,
                        "failed_count": 0,
                        "correct_rate": 0.5,
                    },
                    "final": {
                        "question_count": 10,
                        "graded_count": 10,
                        "failed_count": 0,
                        "correct_rate": 0.5,
                    },
                },
            },
        ),
        (
            "baseline-vs-final-agreement.json",
            AgreementSummary,
            {
                "status": "complete",
                "judge_model": "openai/gpt-oss-120b",
                "count": 50,
                "correct": {"agreement_rate": 0.9, "cohens_kappa": 0.8},
                "declined": {"agreement_rate": 0.9, "cohens_kappa": 0.8},
            },
        ),
    ]

    for filename, schema_cls, sample in samples:
        paths = _required_field_paths(schema_cls, sample)
        assert paths
        for idx, field_path in enumerate(paths):
            run_dir = tmp_path / f"case_{schema_cls.__name__}_{idx}"
            _copy_committed_results(run_dir)
            mutated = json.loads(json.dumps(sample))
            _del_nested(mutated, field_path)
            (run_dir / filename).write_text(json.dumps(mutated))
            leaf = field_path.split(".")[-1]
            with pytest.raises(ValueError) as exc_info:
                generate_report(
                    results_dir=run_dir,
                    out_dir=tmp_path / f"out_{schema_cls.__name__}_{idx}",
                    manifest_path=MANIFEST_PATH,
                )
            assert filename in str(exc_info.value)
            assert leaf in str(exc_info.value)


def test_report_refuses_invalid_grade_paired_differences_value(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)
    grades_payload = {
        "status": "complete",
        "provenance": {"judge_model": "openai/gpt-oss-120b"},
        "variants": {
            "baseline": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
            },
            "final": {
                "question_count": 10,
                "graded_count": 10,
                "failed_count": 0,
                "correct_rate": 0.5,
            },
        },
        "paired_differences": {"paired_count": 10, "correct": [None, 0.0, 1.0]},
    }
    (results_dir / "baseline-vs-final-grades.json").write_text(json.dumps(grades_payload))
    with pytest.raises(ValueError, match="paired_differences\\.correct"):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )


@pytest.mark.parametrize(
    "bad_case",
    [
        "wrong_split",
        "wrong_variant",
        "missing_setup",
        "mismatched_compare_fp",
        "empty_compare_provenance",
        "wrong_compare_split",
        "wrong_compare_variant_without_summary",
    ],
)
def test_report_refuses_wrong_split_variant_missing_setup_or_mismatched_compare(
    tmp_path: Path, bad_case: str
) -> None:
    results_dir = tmp_path / "results"
    _copy_committed_results(results_dir)

    if bad_case == "wrong_split":
        data = json.loads((results_dir / "normalized-tuning.json").read_text())
        data["provenance"]["settings"]["split"] = "heldout"
        (results_dir / "normalized-tuning.json").write_text(json.dumps(data))
    elif bad_case == "wrong_variant":
        data = json.loads((results_dir / "normalized-tuning.json").read_text())
        data["provenance"]["settings"]["variant"] = "tokens256"
        (results_dir / "normalized-tuning.json").write_text(json.dumps(data))
    elif bad_case == "missing_setup":
        data = json.loads((results_dir / "normalized-tuning.json").read_text())
        del data["setups"]["hybrid-rerank"]
        (results_dir / "normalized-tuning.json").write_text(json.dumps(data))
    elif bad_case == "mismatched_compare_fp":
        cmp_data = json.loads((results_dir / "baseline-vs-normalized-tuning.json").read_text())
        cmp_data["after_provenance"]["fingerprint"] = "wrong-fp"
        (results_dir / "baseline-vs-normalized-tuning.json").write_text(json.dumps(cmp_data))
    elif bad_case == "empty_compare_provenance":
        cmp_data = json.loads((results_dir / "baseline-vs-normalized-tuning.json").read_text())
        cmp_data["after_provenance"] = {}
        (results_dir / "baseline-vs-normalized-tuning.json").write_text(json.dumps(cmp_data))
    elif bad_case == "wrong_compare_split":
        cmp_data = json.loads((results_dir / "baseline-vs-normalized-tuning.json").read_text())
        cmp_data["after_provenance"]["settings"]["split"] = "heldout"
        (results_dir / "baseline-vs-normalized-tuning.json").write_text(json.dumps(cmp_data))
    elif bad_case == "wrong_compare_variant_without_summary":
        from evals.identity import fingerprint

        bh = json.loads((results_dir / "baseline-heldout.json").read_text())
        cmp_data = json.loads((results_dir / "baseline-vs-normalized-tuning.json").read_text())
        cmp_data["split"] = "heldout"
        cmp_data["after"] = "final"
        cmp_data["before_provenance"] = {
            **bh["provenance"],
            "fingerprint": fingerprint(bh["provenance"]),
        }
        after_prov = json.loads(json.dumps(bh["provenance"]))
        after_prov["settings"]["variant"] = "wrong-variant"
        after_prov["settings"]["chunking"] = "tokens-384"
        after_prov["settings"]["tokenizer"] = "normalized"
        after_prov["fingerprint"] = fingerprint(after_prov)
        cmp_data["after_provenance"] = after_prov
        (results_dir / "baseline-vs-final-heldout.json").write_text(json.dumps(cmp_data))

    with pytest.raises(ValueError):
        generate_report(
            results_dir=results_dir, out_dir=tmp_path / "out", manifest_path=MANIFEST_PATH
        )


def test_committed_report_matches_generated_output(tmp_path: Path) -> None:
    md_path, json_path = generate_report(
        results_dir=RESULTS_DIR, out_dir=tmp_path, manifest_path=MANIFEST_PATH
    )
    assert (DOCS_EVAL_DIR / "stage-1.md").read_bytes() == md_path.read_bytes()
    assert (DOCS_EVAL_DIR / "stage-1.json").read_bytes() == json_path.read_bytes()
