"""Load and validate committed evaluation summaries for report generation."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Single place naming the 12 expected result files in evals/results/.
EXPECTED_RESULT_FILES: tuple[str, ...] = (
    "baseline-tuning",
    "normalized-tuning",
    "tokens384-tuning",
    "tokens256-tuning",
    "baseline-cached-tuning",
    "tokens384-normalized-tuning",
    "baseline-heldout",
    "final-heldout",
    "baseline-answers",
    "final-answers",
    "baseline-vs-final-grades",
    "baseline-vs-final-agreement",
)

TUNING_VARIANTS: tuple[str, ...] = (
    "baseline-tuning",
    "normalized-tuning",
    "tokens256-tuning",
    "tokens384-tuning",
    "tokens384-normalized-tuning",
    "baseline-cached-tuning",
)

OPTIONAL_COMPARE_FILES: tuple[str, ...] = (
    "baseline-vs-final-heldout",
    "baseline-vs-normalized-tuning",
    "baseline-vs-tokens256-tuning",
    "baseline-vs-tokens384-tuning",
    "baseline-vs-tokens384-normalized-tuning",
    "baseline-vs-baseline-cached-tuning",
)


@dataclass(frozen=True)
class ReportInputs:
    summaries: dict[str, dict[str, Any] | None]
    comparisons: dict[str, dict[str, Any] | None]
    manifest: dict[str, Any]


def _load_valid_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable summary {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Summary must be a JSON object: {path.name}")
    if data.get("status") != "complete":
        raise ValueError(
            f"Refusing non-complete summary {path.name}: status={data.get('status')!r}"
        )
    provenance = data.get("provenance")
    if isinstance(provenance, dict):
        settings = provenance.get("settings")
        if isinstance(settings, dict) and settings.get("partial") is True:
            raise ValueError(f"Refusing partial summary: {path.name}")
    return data


def _check_matching_provenance(
    name_a: str,
    prov_a: dict[str, Any],
    name_b: str,
    prov_b: dict[str, Any],
    *,
    check_reranker: bool = True,
) -> None:
    for field in ("dataset_revision", "sample_hash"):
        if prov_a.get(field) != prov_b.get(field):
            raise ValueError(
                f"{name_a} and {name_b} differ in {field}: "
                f"{prov_a.get(field)} != {prov_b.get(field)}"
            )
    models_a = prov_a.get("models") or {}
    models_b = prov_b.get("models") or {}
    if models_a.get("embedding") != models_b.get("embedding"):
        raise ValueError(
            f"{name_a} and {name_b} differ in embedding model: "
            f"{models_a.get('embedding')} != {models_b.get('embedding')}"
        )
    if check_reranker and models_a.get("reranker") != models_b.get("reranker"):
        raise ValueError(
            f"{name_a} and {name_b} differ in reranker model: "
            f"{models_a.get('reranker')} != {models_b.get('reranker')}"
        )


def _validate_split_group(
    summaries: dict[str, dict[str, Any] | None], names: tuple[str, ...]
) -> None:
    present: list[tuple[str, dict[str, Any]]] = []
    for name in names:
        data = summaries[name]
        if data is not None:
            present.append((name, data))
    if len(present) < 2:
        return
    ref_name, ref_data = present[0]
    ref_prov = ref_data["provenance"]
    for name, data in present[1:]:
        _check_matching_provenance(ref_name, ref_prov, name, data["provenance"])


def load_report_inputs(results_dir: Path, manifest_path: Path) -> ReportInputs:
    """Load expected summaries, optional comparisons, and manifest, rejecting invalid pairs."""
    summaries = {
        name: _load_valid_json(results_dir / f"{name}.json") for name in EXPECTED_RESULT_FILES
    }
    comparisons = {
        name: _load_valid_json(results_dir / f"{name}.json") for name in OPTIONAL_COMPARE_FILES
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    _validate_split_group(summaries, TUNING_VARIANTS)
    _validate_split_group(summaries, ("baseline-heldout", "final-heldout"))

    b_ans, f_ans = summaries["baseline-answers"], summaries["final-answers"]
    if b_ans is not None and f_ans is not None:
        _check_matching_provenance(
            "baseline-answers",
            b_ans["provenance"],
            "final-answers",
            f_ans["provenance"],
            check_reranker=False,
        )
        if b_ans["provenance"].get("models") != f_ans["provenance"].get("models"):
            raise ValueError("baseline-answers and final-answers differ in models")

    for name, comp in comparisons.items():
        if comp is not None:
            _check_matching_provenance(
                f"{name}:before",
                comp["before_provenance"],
                f"{name}:after",
                comp["after_provenance"],
            )

    return ReportInputs(summaries=summaries, comparisons=comparisons, manifest=manifest)
