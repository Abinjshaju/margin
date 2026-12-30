"""Command-line handlers for data preparation, search, answer, and judge runs."""

import argparse
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException

from evals.config import DEFAULT_DATA_DIR
from evals.dataset.loading import prepare
from evals.options import RunOptions
from margin.services.search import RetrievalConfig


def _run_cli(parser: argparse.ArgumentParser, action: Callable[[], None]) -> None:
    from evals.errors import InvalidRun
    from evals.search.embed_cache import ModelUnavailable

    try:
        action()
    except (ValueError, OSError, ModelUnavailable, InvalidRun) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")
    except HTTPException as error:
        parser.exit(1, f"Evaluation stopped: {error.detail}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; this run can be resumed with the same command\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prep = commands.add_parser("prepare", help="Verify/download and sample the pinned dataset")
    prep.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prep.add_argument("--update", action="store_true", help="Replace differing recorded artifacts")

    run_cmd = commands.add_parser("run", help="Run search comparisons or an offline smoke test")
    run_cmd.add_argument("--smoke", action="store_true")
    run_cmd.add_argument(
        "--chunking", choices=RetrievalConfig.CHUNKING_OPTIONS, default="chars-4000"
    )
    run_cmd.add_argument("--split", choices=("tuning", "heldout"))
    run_cmd.add_argument("--variant")
    run_cmd.add_argument("--setups", default="all")
    run_cmd.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    run_cmd.add_argument("--max-cost", type=float, default=0.0)
    run_cmd.add_argument("--limit-documents", type=int)
    run_cmd.add_argument("--limit-questions", type=int)

    ans = commands.add_parser("answers", help="Generate answers for evaluation")
    ans.add_argument("--variant", required=True)
    ans.add_argument("--split", choices=("tuning", "heldout"), default="heldout")
    ans.add_argument("--passages", type=int, default=5)
    ans.add_argument("--questions", choices=("first", "unused"), default="first")
    ans.add_argument("--expand", action="store_true")
    ans.add_argument("--steps", action="store_true")
    ans.add_argument("--chunking", choices=RetrievalConfig.CHUNKING_OPTIONS, default="chars-4000")
    ans.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ans.add_argument("--max-cost", type=float, default=0.0)
    ans.add_argument("--limit-questions", type=int)

    for name, help_text in (
        ("judge", "Grade before/after held-out answers with the judge model"),
        ("label", "Export 50 blinded answers to labels.csv for human review"),
        ("agreement", "Compute human-judge agreement and Cohen's kappa from labels.csv"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--before", required=True)
        sub.add_argument("--after", required=True)
        sub.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        if name == "judge":
            sub.add_argument("--max-cost", type=float, default=0.0)

    cmp_cmd = commands.add_parser(
        "compare", help="Compute paired bootstrap intervals between two runs"
    )
    cmp_cmd.add_argument("--before", required=True)
    cmp_cmd.add_argument("--after", required=True)
    cmp_cmd.add_argument("--split", choices=("tuning", "heldout"), required=True)
    cmp_cmd.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    gate = commands.add_parser("gate", help="Check a stage's fixed pass or fail rule")
    gate.add_argument("stage", choices=("stage2",))

    commands.add_parser("report", help="Generate docs/evaluation/stage-1.{md,json} from results")
    return parser


def _handle_prepare(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        description = prepare(args.data_dir, update=args.update)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(
        f"Prepared {description.sample_size} documents; "
        f"{len(description.splits['tuning'])} tuning / "
        f"{len(description.splits['heldout'])} held-out questions"
    )


def _handle_run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.search.runner import run
    from evals.search.smoke import run_smoke
    from evals.setups import select_setups

    def execute() -> None:
        if args.smoke:
            summary = run_smoke(chunking=args.chunking)
            print(
                f"Smoke passed: {len(summary['setups'])} setups, "
                f"{summary['question_count']} scored questions, {summary['skipped_count']} skipped"
            )
            return
        if not args.split or not args.variant:
            parser.error("real runs require --split and --variant")
        options = RunOptions(
            setups=tuple(select_setups(args.setups)),
            split=args.split,
            variant=args.variant,
            max_cost=args.max_cost,
            data_dir=args.data_dir,
            limit_documents=args.limit_documents,
            limit_questions=args.limit_questions,
            chunking=args.chunking,
        )
        path = run(options)
        label = "Partial run" if args.limit_documents or args.limit_questions else "Run"
        print(f"{label} saved: {path.name}")

    _run_cli(parser, execute)


def _handle_answers(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.answers.generation import run_answers

    def execute() -> None:
        options = RunOptions(
            setups=("hybrid-rerank",),
            split=args.split,
            variant=args.variant,
            max_cost=args.max_cost,
            data_dir=args.data_dir,
            limit_questions=args.limit_questions,
            chunking=args.chunking,
            passages=args.passages,
            questions=args.questions,
            expand=args.expand,
            steps=args.steps,
        )
        path = run_answers(options)
        label = "Partial answers" if args.limit_questions else "Answers"
        print(f"{label} saved: {path.name}")

    _run_cli(parser, execute)


def _handle_judge(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.grading.judge import run_judge

    def execute() -> None:
        path = run_judge(args.before, args.after, data_dir=args.data_dir, max_cost=args.max_cost)
        if path is not None:
            print(f"Grades saved: {path.name}")

    _run_cli(parser, execute)


def _handle_label(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.grading.labels import export_labels

    _run_cli(
        parser,
        lambda: print(
            f"Labels exported: {export_labels(args.before, args.after, data_dir=args.data_dir)}"
        ),
    )


def _handle_agreement(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.grading.labels import compute_agreement

    def execute() -> None:
        path = compute_agreement(args.before, args.after, data_dir=args.data_dir)
        print(f"Agreement saved: {path.name}")

    _run_cli(parser, execute)


def _handle_compare(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.search.compare import compare_runs

    def execute() -> None:
        path = compare_runs(args.before, args.after, args.split, data_dir=args.data_dir)
        print(f"Comparison saved: {path.name}")

    _run_cli(parser, execute)


def _handle_report(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.report.build import generate_report

    del args

    def execute() -> None:
        md_path, json_path = generate_report()
        print(f"Report saved: {md_path.name}, {json_path.name}")

    _run_cli(parser, execute)


def _handle_gate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from evals.report.stage2 import check_gate

    del args

    def execute() -> None:
        gate = check_gate()
        for name, row in gate["metrics"].items():
            print(f"{name}: {row['before']:.4f} before, {row['after']:.4f} after")
        if not gate["passed"]:
            parser.exit(1, f"FAIL: a measure dropped by more than {gate['max_drop']}\n")
        print("PASS")

    _run_cli(parser, execute)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    handlers = {
        "prepare": _handle_prepare,
        "run": _handle_run,
        "answers": _handle_answers,
        "judge": _handle_judge,
        "label": _handle_label,
        "agreement": _handle_agreement,
        "compare": _handle_compare,
        "gate": _handle_gate,
        "report": _handle_report,
    }
    handlers[args.command](parser, args)
