"""Load and validate committed evaluation summaries using typed Pydantic schemas."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from evals.identity import fingerprint
from evals.report_schemas import (
    AgreementSummary,
    AnswerSummary,
    CompareSummary,
    GradesSummary,
    SearchProvenance,
    SearchSummary,
)

TModel = TypeVar("TModel", bound=BaseModel)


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

SPECS_BY_NAME: dict[str, ExpectedSummarySpec] = {spec.name: spec for spec in EXPECTED_SUMMARIES}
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

SummaryModel = SearchSummary | AnswerSummary | GradesSummary | AgreementSummary


@dataclass(frozen=True)
class ReportInputs:
    summaries: dict[str, SummaryModel | None]
    comparisons: dict[str, CompareSummary | None]
    manifest: dict[str, Any]


def _parse_json_model(path: Path, model_cls: type[TModel]) -> TModel | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable summary {path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Summary must be a JSON object: {path.name}")
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first["loc"]) or "root"
        raise ValueError(f"{path.name}: invalid field {loc!r}: {first['msg']}") from exc


def _check_expected_settings(
    ctx: str,
    settings: Any,
    spec: ExpectedSummarySpec,
    *,
    check_chunking_tokenizer: bool = True,
) -> None:
    if settings.partial is True:
        raise ValueError(f"Refusing partial summary: {ctx}")
    if spec.split is not None and settings.split != spec.split:
        raise ValueError(f"{ctx} has split {settings.split!r}, expected {spec.split!r}")
    if spec.variant is not None and settings.variant != spec.variant:
        raise ValueError(f"{ctx} has variant {settings.variant!r}, expected {spec.variant!r}")
    if check_chunking_tokenizer:
        if spec.chunking is not None and settings.chunking != spec.chunking:
            raise ValueError(
                f"{ctx} has chunking {settings.chunking!r}, expected {spec.chunking!r}"
            )
        if spec.tokenizer is not None and settings.tokenizer != spec.tokenizer:
            raise ValueError(
                f"{ctx} has tokenizer {settings.tokenizer!r}, expected {spec.tokenizer!r}"
            )


def _validate_summary(spec: ExpectedSummarySpec, model: SummaryModel) -> None:
    ctx = f"{spec.name}.json"
    if isinstance(model, SearchSummary):
        _check_expected_settings(ctx, model.provenance.settings, spec)
    elif isinstance(model, AnswerSummary):
        _check_expected_settings(
            ctx, model.provenance.settings, spec, check_chunking_tokenizer=False
        )
    elif isinstance(model, GradesSummary):
        for name in (spec.before, spec.after):
            if name is None or name not in model.variants:
                raise ValueError(f"{ctx} is missing variant {name!r}")


def _check_matching_provenance(
    name_a: str,
    prov_a: Any,
    name_b: str,
    prov_b: Any,
    *,
    check_reranker: bool = True,
) -> None:
    if prov_a.dataset_revision != prov_b.dataset_revision:
        raise ValueError(
            f"{name_a} and {name_b} differ in dataset_revision: "
            f"{prov_a.dataset_revision} != {prov_b.dataset_revision}"
        )
    if prov_a.sample_hash != prov_b.sample_hash:
        raise ValueError(
            f"{name_a} and {name_b} differ in sample_hash: "
            f"{prov_a.sample_hash} != {prov_b.sample_hash}"
        )
    if prov_a.models.embedding != prov_b.models.embedding:
        raise ValueError(
            f"{name_a} and {name_b} differ in embedding model: "
            f"{prov_a.models.embedding} != {prov_b.models.embedding}"
        )
    if check_reranker and prov_a.models.reranker != prov_b.models.reranker:
        raise ValueError(
            f"{name_a} and {name_b} differ in reranker model: "
            f"{prov_a.models.reranker} != {prov_b.models.reranker}"
        )


def _validate_comparison_against_summary(
    comp_name: str,
    comp_prov: SearchProvenance,
    summary_name: str,
    summary: SearchSummary,
) -> None:
    sum_prov = summary.provenance
    if comp_prov.fingerprint:
        if sum_prov.fingerprint and comp_prov.fingerprint != sum_prov.fingerprint:
            raise ValueError(f"{comp_name} fingerprint does not match {summary_name}")
        raw_sum_prov = {
            k: v
            for k, v in summary.model_dump(by_alias=True)["provenance"].items()
            if k != "fingerprint"
        }
        if comp_prov.fingerprint != fingerprint(raw_sum_prov):
            raise ValueError(f"{comp_name} provenance fingerprint differs from {summary_name}")
    if comp_prov.commit != sum_prov.commit:
        raise ValueError(f"{comp_name} differs from {summary_name} in commit")
    _check_matching_provenance(comp_name, comp_prov, summary_name, sum_prov)


def _validate_comparison(
    spec: ExpectedCompareSpec,
    comp: CompareSummary,
    summaries: dict[str, SummaryModel | None],
) -> None:
    ctx = f"{spec.name}.json"
    if comp.split != spec.split:
        raise ValueError(f"{ctx} has split {comp.split!r}, expected {spec.split!r}")
    if comp.before != spec.before or comp.after != spec.after:
        raise ValueError(
            f"{ctx} compares {comp.before!r} vs {comp.after!r}, "
            f"expected {spec.before!r} vs {spec.after!r}"
        )
    _check_matching_provenance(
        f"{spec.name}:before", comp.before_provenance, f"{spec.name}:after", comp.after_provenance
    )
    _check_expected_settings(
        f"{ctx}:before", comp.before_provenance.settings, SPECS_BY_NAME[spec.before_summary]
    )
    _check_expected_settings(
        f"{ctx}:after", comp.after_provenance.settings, SPECS_BY_NAME[spec.after_summary]
    )

    for side_prov, sum_name in (
        (comp.before_provenance, spec.before_summary),
        (comp.after_provenance, spec.after_summary),
    ):
        summary = summaries.get(sum_name)
        if isinstance(summary, SearchSummary):
            _validate_comparison_against_summary(spec.name, side_prov, sum_name, summary)


def _validate_split_group(
    summaries: dict[str, SummaryModel | None], names: tuple[str, ...]
) -> None:
    present: list[tuple[str, SearchSummary]] = [
        (name, s) for name in names if isinstance((s := summaries[name]), SearchSummary)
    ]
    if len(present) < 2:
        return
    ref_name, ref_data = present[0]
    for name, data in present[1:]:
        _check_matching_provenance(ref_name, ref_data.provenance, name, data.provenance)


def load_report_inputs(results_dir: Path, manifest_path: Path) -> ReportInputs:
    """Load and validate expected summaries, comparisons, and manifest."""
    kind_models: dict[str, type[SummaryModel]] = {
        "search": SearchSummary,
        "answers": AnswerSummary,
        "grades": GradesSummary,
        "agreement": AgreementSummary,
    }
    summaries: dict[str, SummaryModel | None] = {}
    for spec in EXPECTED_SUMMARIES:
        model = _parse_json_model(results_dir / f"{spec.name}.json", kind_models[spec.kind])
        if model is not None:
            _validate_summary(spec, model)
        summaries[spec.name] = model

    comparisons: dict[str, CompareSummary | None] = {}
    for comp_spec in EXPECTED_COMPARISONS:
        comp = _parse_json_model(results_dir / f"{comp_spec.name}.json", CompareSummary)
        if comp is not None:
            _validate_comparison(comp_spec, comp, summaries)
        comparisons[comp_spec.name] = comp

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_split_group(summaries, TUNING_VARIANTS)
    _validate_split_group(summaries, ("baseline-heldout", "final-heldout"))

    b_ans, f_ans = summaries["baseline-answers"], summaries["final-answers"]
    if isinstance(b_ans, AnswerSummary) and isinstance(f_ans, AnswerSummary):
        _check_matching_provenance(
            "baseline-answers",
            b_ans.provenance,
            "final-answers",
            f_ans.provenance,
            check_reranker=False,
        )
        if b_ans.provenance.models != f_ans.provenance.models:
            raise ValueError("baseline-answers and final-answers differ in models")

    return ReportInputs(summaries=summaries, comparisons=comparisons, manifest=manifest)
