"""Prepare evaluation data without loading application or model providers."""

import argparse

from evals.dataset import prepare
from evals.download import DEFAULT_DATA_DIR


def main() -> None:
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Verify/download and sample the pinned dataset")
    command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    command.add_argument(
        "--update", action="store_true", help="Replace differing recorded artifacts"
    )
    arguments = parser.parse_args()
    try:
        description = prepare(arguments.data_dir, update=arguments.update)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(
        f"Prepared {description.sample_size} documents; "
        f"{len(description.splits['tuning'])} tuning / "
        f"{len(description.splits['heldout'])} held-out questions"
    )


if __name__ == "__main__":
    main()
