"""Load and validate committed evaluation summaries for report generation."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.identity import fingerprint
from evals.metrics import RETRIEVAL_METRICS


@dataclass(frozen=True)
class ExpectedSummarySpec:
    name: str
    kind: str
    split: str | None = None
    variant: str | None = None
    chunking: str | None = None
    tokenizer: str | None = None
    before: str | None = None
    after: str | None = None


@dataclass(frozen=True)
class ExpectedCompareSpec:
    name: str
    split: str
    before: str
    after: str
    before_summary: str
    after_summary: str


# Single table stating each expected file, its split, and its variant.
EXPECTED_SUMMARIES: tuple[ExpectedSummarySpec, ...] = (
    ExpectedSummarySpec(
        "baseline-tuning", "search", "tuning", "baseline", "chars-4000", "whitespace"
    ),
    ExpectedSummarySpec(
        "normalized-tuning", "search", "tuning", "normalized", "chars-4000", "normalized"
    ),
    ExpectedSummarySpec(
        "tokens384-tuning", "search", "tuning", "tokens384", "tokens-384", "whitespace"
    ),
    ExpectedSummarySpec(
        "tokens256-tuning", "search", "tuning", "tokens256", "tokens-256", "whitespace"
    ),
    ExpectedSummarySpec(
        "baseline-cached-tuning", "search", "tuning", "baseline-cached", "chars-4000", "whitespace"
    ),
    ExpectedSummarySpec(
        "tokens384-normalized-tuning",
        "search",
        "tuning",
        "tokens384-normalized",
        "tokens-384",
        "normalized",
    ),
    ExpectedSummarySpec(
        "baseline-heldout", "search", "heldout", "baseline", "chars-4000", "whitespace"
    ),
    ExpectedSummarySpec("final-heldout", "search", "heldout", "final", "tokens-384", "normalized"),
    ExpectedSummarySpec("baseline-answers", "answers", "heldout", "baseline"),
    ExpectedSummarySpec("final-answers", "answers", "heldout", "final"),
    ExpectedSummarySpec("baseline-vs-final-grades", "grades", before="baseline", after="final"),
    ExpectedSummarySpec(
        "baseline-vs-final-agreement", "agreement", before="baseline", after="final"
    ),
)

EXPECTED_RESULT_FILES: tuple[str, ...] = tuple(spec.name for spec in EXPECTED_SUMMARIES)
TUNING_SPECS: tuple[ExpectedSummarySpec, ...] = tuple(
    spec for spec in EXPECTED_SUMMARIES if spec.kind == "search" and spec.split == "tuning"
)
TUNING_VARIANTS: tuple[str, ...] = tuple(spec.name for spec in TUNING_SPECS)

EXPECTED_COMPARISONS: tuple[ExpectedCompareSpec, ...] = (
    ExpectedCompareSpec(
        "baseline-vs-final-heldout",
        "heldout",
        "baseline",
        "final",
        "baseline-heldout",
        "final-heldout",
    ),
    ExpectedCompareSpec(
        "baseline-vs-normalized-tuning",
        "tuning",
        "baseline",
        "normalized",
        "baseline-tuning",
        "normalized-tuning",
    ),
    ExpectedCompareSpec(
        "baseline-vs-tokens256-tuning",
        "tuning",
        "baseline",
        "tokens256",
        "baseline-tuning",
        "tokens256-tuning",
    ),
    ExpectedCompareSpec(
        "baseline-vs-tokens384-tuning",
        "tuning",
        "baseline",
        "tokens384",
        "baseline-tuning",
        "tokens384-tuning",
    ),
    ExpectedCompareSpec(
        "baseline-vs-tokens384-normalized-tuning",
        "tuning",
        "baseline",
        "tokens384-normalized",
        "baseline-tuning",
        "tokens384-normalized-tuning",
    ),
    ExpectedCompareSpec(
        "baseline-vs-baseline-cached-tuning",
        "tuning",
        "baseline",
        "baseline-cached",
        "baseline-tuning",
        "baseline-cached-tuning",
    ),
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


def _require_dict(mapping: dict[str, Any], key: str, context: str) -> dict[str, Any]:
    val = mapping.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"Missing or invalid {key!r} in {context}")
    return val


def _validate_search_summary(spec: ExpectedSummarySpec, data: dict[str, Any]) -> None:
    ctx = f"{spec.name}.json"
    prov = _require_dict(data, "provenance", ctx)
    settings = _require_dict(prov, "settings", ctx)
    if settings.get("split") != spec.split:
        raise ValueError(f"{ctx} has split {settings.get('split')!r}, expected {spec.split!r}")
    if settings.get("variant") != spec.variant:
        raise ValueError(
            f"{ctx} has variant {settings.get('variant')!r}, expected {spec.variant!r}"
        )
    if not isinstance(data.get("question_count"), int):
        raise ValueError(f"{ctx} is missing integer 'question_count'")
    setups = _require_dict(data, "setups", ctx)
    hr = _require_dict(setups, "hybrid-rerank", ctx)
    means = _require_dict(hr, "means", ctx)
    for metric in RETRIEVAL_METRICS:
        if not isinstance(means.get(metric), (int, float)):
            raise ValueError(f"{ctx} is missing metric {metric!r} in hybrid-rerank")


def _validate_answers_summary(spec: ExpectedSummarySpec, data: dict[str, Any]) -> None:
    ctx = f"{spec.name}.json"
    prov = _require_dict(data, "provenance", ctx)
    settings = prov.get("settings")
    if isinstance(settings, dict):
        if "split" in settings and settings.get("split") != spec.split:
            raise ValueError(f"{ctx} has split {settings.get('split')!r}, expected {spec.split!r}")
        if "variant" in settings and settings.get("variant") != spec.variant:
            raise ValueError(
                f"{ctx} has variant {settings.get('variant')!r}, expected {spec.variant!r}"
            )
    if not isinstance(data.get("question_count"), int):
        raise ValueError(f"{ctx} is missing integer 'question_count'")
    tokens = _require_dict(data, "tokens", ctx)
    for field in ("total_prompt_tokens", "total_completion_tokens"):
        if not isinstance(tokens.get(field), (int, float)):
            raise ValueError(f"{ctx} is missing {field!r} in tokens")


def _validate_grades_summary(spec: ExpectedSummarySpec, data: dict[str, Any]) -> None:
    ctx = f"{spec.name}.json"
    variants = _require_dict(data, "variants", ctx)
    for name in (spec.before, spec.after):
        if name is None or not isinstance(variants.get(name), dict):
            raise ValueError(f"{ctx} is missing variant {name!r}")


def _validate_agreement_summary(spec: ExpectedSummarySpec, data: dict[str, Any]) -> None:
    ctx = f"{spec.name}.json"
    if not isinstance(data.get("count"), int):
        raise ValueError(f"{ctx} is missing integer 'count'")
    for dim in ("correct", "declined"):
        section = _require_dict(data, dim, ctx)
        if not isinstance(section.get("agreement_rate"), (int, float)) or not isinstance(
            section.get("cohens_kappa"), (int, float)
        ):
            raise ValueError(f"{ctx} is missing agreement metrics for {dim!r}")


def _validate_summary(spec: ExpectedSummarySpec, data: dict[str, Any]) -> None:
    if spec.kind == "search":
        _validate_search_summary(spec, data)
    elif spec.kind == "answers":
        _validate_answers_summary(spec, data)
    elif spec.kind == "grades":
        _validate_grades_summary(spec, data)
    elif spec.kind == "agreement":
        _validate_agreement_summary(spec, data)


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


def _validate_comparison_against_summary(
    comp_name: str, comp_prov: dict[str, Any], summary_name: str, summary: dict[str, Any]
) -> None:
    summary_prov = _require_dict(summary, "provenance", f"{summary_name}.json")
    comp_fp = comp_prov.get("fingerprint")
    if isinstance(comp_fp, str) and comp_fp:
        summary_fp = summary.get("fingerprint")
        if isinstance(summary_fp, str) and summary_fp:
            if comp_fp != summary_fp:
                raise ValueError(f"{comp_name} fingerprint does not match {summary_name}")
            return
        if "settings" in summary_prov and "models" in summary_prov and "commit" in summary_prov:
            if comp_fp != fingerprint(summary_prov):
                raise ValueError(f"{comp_name} provenance fingerprint differs from {summary_name}")
            return
    for field in ("commit", "settings", "dataset_revision", "sample_hash", "models"):
        if field in comp_prov and field in summary_prov and comp_prov[field] != summary_prov[field]:
            raise ValueError(f"{comp_name} differs from {summary_name} in {field}")


def _validate_comparison(
    spec: ExpectedCompareSpec,
    data: dict[str, Any],
    summaries: dict[str, dict[str, Any] | None],
) -> None:
    ctx = f"{spec.name}.json"
    if data.get("split") != spec.split:
        raise ValueError(f"{ctx} has split {data.get('split')!r}, expected {spec.split!r}")
    if data.get("before") != spec.before or data.get("after") != spec.after:
        raise ValueError(
            f"{ctx} compares {data.get('before')!r} vs {data.get('after')!r}, "
            f"expected {spec.before!r} vs {spec.after!r}"
        )
    b_prov = _require_dict(data, "before_provenance", ctx)
    a_prov = _require_dict(data, "after_provenance", ctx)
    _check_matching_provenance(f"{spec.name}:before", b_prov, f"{spec.name}:after", a_prov)

    setups = _require_dict(data, "setups", ctx)
    hr = _require_dict(setups, "hybrid-rerank", ctx)
    metrics = _require_dict(hr, "metrics", ctx)
    for metric in RETRIEVAL_METRICS:
        entry = _require_dict(metrics, metric, ctx)
        for key in ("mean_diff", "ci_low", "ci_high"):
            if not isinstance(entry.get(key), (int, float)):
                raise ValueError(f"{ctx} metric {metric!r} is missing {key!r}")

    for side_prov, sum_name in (
        (b_prov, spec.before_summary),
        (a_prov, spec.after_summary),
    ):
        summary = summaries.get(sum_name)
        if summary is not None:
            _validate_comparison_against_summary(spec.name, side_prov, sum_name, summary)


def _validate_split_group(
    summaries: dict[str, dict[str, Any] | None], names: tuple[str, ...]
) -> None:
    present = [(name, s) for name in names if (s := summaries[name]) is not None]
    if len(present) < 2:
        return
    ref_name, ref_data = present[0]
    ref_prov = ref_data["provenance"]
    for name, data in present[1:]:
        _check_matching_provenance(ref_name, ref_prov, name, data["provenance"])


def load_report_inputs(results_dir: Path, manifest_path: Path) -> ReportInputs:
    """Load and validate expected summaries, comparisons, and manifest."""
    summaries: dict[str, dict[str, Any] | None] = {}
    for spec in EXPECTED_SUMMARIES:
        data = _load_valid_json(results_dir / f"{spec.name}.json")
        if data is not None:
            _validate_summary(spec, data)
        summaries[spec.name] = data

    comparisons: dict[str, dict[str, Any] | None] = {}
    for comp_spec in EXPECTED_COMPARISONS:
        comp = _load_valid_json(results_dir / f"{comp_spec.name}.json")
        if comp is not None:
            _validate_comparison(comp_spec, comp, summaries)
        comparisons[comp_spec.name] = comp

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

    return ReportInputs(summaries=summaries, comparisons=comparisons, manifest=manifest)
