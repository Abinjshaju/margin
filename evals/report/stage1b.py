"""Entry point for generating the Stage 1b held-out evaluation report."""

import json
from pathlib import Path

from evals import results
from evals.report.stage1b_inputs import load_stage1b_inputs, stage1b_missing_files
from evals.report.stage1b_render import build_stage1b_payload, render_stage1b_markdown

DOCS_EVAL_DIR = Path(__file__).resolve().parents[2] / "docs" / "evaluation"


def generate_stage1b_report(
    *,
    results_dir: Path = results.RESULTS_DIR,
    out_dir: Path = DOCS_EVAL_DIR,
) -> tuple[Path, Path] | None:
    """Generate docs/evaluation/stage-1b.{md,json} when all three Stage 1b files exist."""
    missing = stage1b_missing_files(results_dir)
    if missing:
        print(f"Stage 1b report skipped: missing {', '.join(missing)}")
        return None

    inputs = load_stage1b_inputs(results_dir)
    payload = build_stage1b_payload(inputs)
    markdown = render_stage1b_markdown(payload)

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "stage-1b.md"
    json_path = out_dir / "stage-1b.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path
