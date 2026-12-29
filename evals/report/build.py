"""Entry point for generating deterministic Stage 1 Markdown and JSON reports."""

import json
from pathlib import Path

from evals import results
from evals.report import answers as report_answers
from evals.report import inputs as report_inputs
from evals.report import payload as report_payload
from evals.report import search as report_search
from evals.report import stage1b as report_stage1b

DOCS_EVAL_DIR = Path(__file__).resolve().parents[2] / "docs" / "evaluation"
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifest.json"


def generate_report(
    *,
    results_dir: Path = results.RESULTS_DIR,
    out_dir: Path = DOCS_EVAL_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> tuple[Path, Path]:
    """Generate deterministic docs/evaluation/stage-1.md and stage-1.json."""
    inputs = report_inputs.load_report_inputs(results_dir, manifest_path)
    payload = report_payload.build_report_payload(inputs)
    sections = [
        *report_search.render_search_sections(payload),
        "",
        *report_answers.render_answer_sections(payload),
        "",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "stage-1.md"
    json_path = out_dir / "stage-1.json"
    md_path.write_text("\n".join(sections), encoding="utf-8")
    json_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    report_stage1b.generate_stage1b_report(results_dir=results_dir, out_dir=out_dir)
    return md_path, json_path
