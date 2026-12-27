"""Prepare data or run reproducible retrieval evaluations."""

import argparse
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException

from evals.dataset import prepare
from evals.download import DEFAULT_DATA_DIR
from evals.options import RunOptions
from margin.services.search import RetrievalConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Verify/download and sample the pinned dataset")
    command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    command.add_argument(
        "--update", action="store_true", help="Replace differing recorded artifacts"
    )
    evaluation = commands.add_parser("run", help="Run search comparisons or an offline smoke test")
    evaluation.add_argument("--smoke", action="store_true")
    evaluation.add_argument(
        "--chunking", choices=RetrievalConfig.CHUNKING_OPTIONS, default="chars-4000"
    )
    evaluation.add_argument(
        "--tokenizer", choices=RetrievalConfig.TOKENIZER_OPTIONS, default="whitespace"
    )
    evaluation.add_argument("--split", choices=("tuning", "heldout"))
    evaluation.add_argument("--variant")
    evaluation.add_argument("--setups", default="all")
    evaluation.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    evaluation.add_argument("--max-cost", type=float, default=0.0)
    evaluation.add_argument("--limit-documents", type=int)
    evaluation.add_argument("--limit-questions", type=int)
    ans = commands.add_parser("answers", help="Generate held-out answers for evaluation")
    ans.add_argument("--variant", required=True)
    ans.add_argument("--chunking", choices=RetrievalConfig.CHUNKING_OPTIONS, default="chars-4000")
    ans.add_argument("--tokenizer", choices=RetrievalConfig.TOKENIZER_OPTIONS, default="whitespace")
    ans.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ans.add_argument("--max-cost", type=float, default=0.0)
    ans.add_argument("--limit-questions", type=int)
    arguments = parser.parse_args()
    if arguments.command == "run":
        _run_command(parser, arguments)
        return
    if arguments.command == "answers":
        _answers_command(parser, arguments)
        return
    try:
        description = prepare(arguments.data_dir, update=arguments.update)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(
        f"Prepared {description.sample_size} documents; "
        f"{len(description.splits['tuning'])} tuning / "
        f"{len(description.splits['heldout'])} held-out questions"
    )


def _run_cli(parser: argparse.ArgumentParser, action: Callable[[], None]) -> None:
    from evals.embed_cache import ModelUnavailable
    from evals.scoring import InvalidRun

    try:
        action()
    except (ValueError, OSError, ModelUnavailable, InvalidRun) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")
    except HTTPException as error:
        parser.exit(1, f"Evaluation stopped: {error.detail}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; this run can be resumed with the same command\n")


def _run_command(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    from evals.runner import run
    from evals.setups import select_setups
    from evals.smoke import run_smoke

    def execute() -> None:
        if arguments.smoke:
            summary = run_smoke(chunking=arguments.chunking, tokenizer=arguments.tokenizer)
            print(
                f"Smoke passed: {len(summary['setups'])} setups, "
                f"{summary['question_count']} scored questions, {summary['skipped_count']} skipped"
            )
            return
        if not arguments.split or not arguments.variant:
            parser.error("real runs require --split and --variant")
        options = RunOptions(
            setups=tuple(select_setups(arguments.setups)),
            split=arguments.split,
            variant=arguments.variant,
            max_cost=arguments.max_cost,
            data_dir=arguments.data_dir,
            limit_documents=arguments.limit_documents,
            limit_questions=arguments.limit_questions,
            chunking=arguments.chunking,
            tokenizer=arguments.tokenizer,
        )
        path = run(options)
        label = "Partial run" if arguments.limit_documents or arguments.limit_questions else "Run"
        print(f"{label} saved: {path.name}")

    _run_cli(parser, execute)


def _answers_command(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    from evals.answers import run_answers

    def execute() -> None:
        options = RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant=arguments.variant,
            max_cost=arguments.max_cost,
            data_dir=arguments.data_dir,
            limit_questions=arguments.limit_questions,
            chunking=arguments.chunking,
            tokenizer=arguments.tokenizer,
        )
        path = run_answers(options)
        label = "Partial answers" if arguments.limit_questions else "Answers"
        print(f"{label} saved: {path.name}")

    _run_cli(parser, execute)


if __name__ == "__main__":
    main()
