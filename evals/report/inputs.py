"""Load and validate committed evaluation summaries using typed Pydantic schemas."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from evals.identity import fingerprint
from evals.report.expected_files import (
    EXPECTED_COMPARISONS,
    EXPECTED_SUMMARIES,
    FIRST_BUILD_COMPARISONS,
    FIRST_BUILD_SUMMARIES,
    FIRST_BUILD_TUNING_VARIANTS,
    SPECS_BY_NAME,
    TUNING_VARIANTS,
    ExpectedCompareSpec,
    ExpectedSummarySpec,
)
from evals.report.schemas import (
    AgreementSummary,
    AnswerSummary,
    CompareProvenance,
    CompareSummary,
    GradesSummary,
    SearchSummary,
)

TModel = TypeVar("TModel", bound=BaseModel)

SummaryModel = SearchSummary | AnswerSummary | GradesSummary | AgreementSummary


@dataclass(frozen=True)
class BuildInputs:
    summaries: dict[str, SummaryModel | None]
    comparisons: dict[str, CompareSummary | None]


@dataclass(frozen=True)
class ReportInputs:
    summaries: dict[str, SummaryModel | None]
    comparisons: dict[str, CompareSummary | None]
    manifest: dict[str, Any]
    first_build: BuildInputs | None = None


def parse_json_model(path: Path, model_cls: type[TModel]) -> TModel | None:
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


_parse_json_model = parse_json_model


def _check_expected_settings(
    ctx: str,
    settings: Any,
    spec: ExpectedSummarySpec,
) -> None:
    if settings.partial is True:
        raise ValueError(f"Refusing partial summary: {ctx}")
    if spec.split is not None and settings.split != spec.split:
        raise ValueError(f"{ctx} has split {settings.split!r}, expected {spec.split!r}")
    if spec.variant is not None and settings.variant != spec.variant:
        raise ValueError(f"{ctx} has variant {settings.variant!r}, expected {spec.variant!r}")
    if spec.chunking is not None and settings.chunking != spec.chunking:
        raise ValueError(f"{ctx} has chunking {settings.chunking!r}, expected {spec.chunking!r}")
    if spec.tokenizer is not None and settings.tokenizer != spec.tokenizer:
        raise ValueError(f"{ctx} has tokenizer {settings.tokenizer!r}, expected {spec.tokenizer!r}")
    if spec.expected_passages is not None:
        actual_passages = settings.passages if settings.passages is not None else 5
        if actual_passages != spec.expected_passages:
            raise ValueError(
                f"{ctx} has passages {actual_passages!r}, expected {spec.expected_passages!r}"
            )


def _validate_summary(spec: ExpectedSummarySpec, model: SummaryModel) -> None:
    ctx = f"{spec.name}.json"
    if isinstance(model, (SearchSummary, AnswerSummary)):
        _check_expected_settings(ctx, model.provenance.settings, spec)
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
    check_search_identities: bool = False,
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
    if check_search_identities:
        for field in ("sample_text_hash", "provider_fingerprint"):
            val_a, val_b = getattr(prov_a, field, None), getattr(prov_b, field, None)
            if val_a != val_b:
                raise ValueError(f"{name_a} and {name_b} differ in {field}: {val_a} != {val_b}")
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
    comp_prov: CompareProvenance,
    summary_name: str,
    summary: SearchSummary,
) -> None:
    sum_prov = summary.provenance
    if sum_prov.fingerprint and comp_prov.fingerprint != sum_prov.fingerprint:
        raise ValueError(f"{comp_name} fingerprint does not match {summary_name}")
    raw_sum_prov = {
        k: v
        for k, v in summary.model_dump(by_alias=True)["provenance"].items()
        if k != "fingerprint"
    }
    if sum_prov.settings.passages is None:
        raw_sum_prov["settings"] = {
            k: v for k, v in raw_sum_prov["settings"].items() if k != "passages"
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
        f"{spec.name}:before",
        comp.before_provenance,
        f"{spec.name}:after",
        comp.after_provenance,
        check_search_identities=True,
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
        _check_matching_provenance(
            ref_name,
            ref_data.provenance,
            name,
            data.provenance,
            check_search_identities=True,
        )


def _validate_search_build_uniformity(
    summaries: dict[str, SummaryModel | None],
    comparisons: dict[str, CompareSummary | None],
    *,
    build_label: str,
    expected_passage_recall: bool | None = None,
) -> None:
    items: list[tuple[str, bool]] = [
        (name, s.setups.hybrid_rerank.means.passage_recall_5 is not None)
        for name, s in summaries.items()
        if isinstance(s, SearchSummary)
    ]
    items.extend(
        (name, "passage_recall@5" in c.setups.hybrid_rerank.metrics)
        for name, c in comparisons.items()
        if isinstance(c, CompareSummary)
    )
    if not items:
        return
    ref_name, ref_has_pr5 = items[0]
    for name, has_pr5 in items:
        if expected_passage_recall is not None and has_pr5 != expected_passage_recall:
            raise ValueError(
                f"{build_label}/{name}.json passage_recall@5 presence ({has_pr5}) "
                f"does not match expected build ({expected_passage_recall})"
            )
        if has_pr5 != ref_has_pr5:
            raise ValueError(
                f"{build_label}/{ref_name}.json and {build_label}/{name}.json "
                "differ in passage_recall@5 availability (mixed builds)"
            )


def _load_build(
    build_dir: Path,
    summary_specs: tuple[ExpectedSummarySpec, ...],
    compare_specs: tuple[ExpectedCompareSpec, ...],
    tuning_names: tuple[str, ...],
    *,
    build_label: str,
    expected_passage_recall: bool | None = None,
) -> BuildInputs:
    kind_models: dict[str, type[SummaryModel]] = {
        "search": SearchSummary,
        "answers": AnswerSummary,
        "grades": GradesSummary,
        "agreement": AgreementSummary,
    }
    summaries: dict[str, SummaryModel | None] = {}
    for spec in summary_specs:
        model = _parse_json_model(build_dir / f"{spec.name}.json", kind_models[spec.kind])
        if model is not None:
            _validate_summary(spec, model)
        summaries[spec.name] = model

    comparisons: dict[str, CompareSummary | None] = {}
    for comp_spec in compare_specs:
        comp = _parse_json_model(build_dir / f"{comp_spec.name}.json", CompareSummary)
        comparisons[comp_spec.name] = comp

    _validate_search_build_uniformity(
        summaries,
        comparisons,
        build_label=build_label,
        expected_passage_recall=expected_passage_recall,
    )

    for comp_spec in compare_specs:
        comp = comparisons[comp_spec.name]
        if comp is not None:
            _validate_comparison(comp_spec, comp, summaries)

    _validate_split_group(summaries, tuning_names)
    _validate_split_group(summaries, ("baseline-heldout", "final-heldout"))

    b_ans, f_ans = summaries.get("baseline-answers"), summaries.get("final-answers")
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

    return BuildInputs(summaries=summaries, comparisons=comparisons)


def load_report_inputs(results_dir: Path, manifest_path: Path) -> ReportInputs:
    """Load and validate expected summaries, comparisons, and manifest."""
    first_build_dir = results_dir / "first-build"
    has_first_build = first_build_dir.is_dir()
    main_build = _load_build(
        results_dir,
        EXPECTED_SUMMARIES,
        EXPECTED_COMPARISONS,
        TUNING_VARIANTS,
        build_label="second-build" if has_first_build else "results",
        expected_passage_recall=True if has_first_build else None,
    )
    first_build: BuildInputs | None = None
    if has_first_build:
        first_build = _load_build(
            first_build_dir,
            FIRST_BUILD_SUMMARIES,
            FIRST_BUILD_COMPARISONS,
            FIRST_BUILD_TUNING_VARIANTS,
            build_label="first-build",
            expected_passage_recall=False,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ReportInputs(
        summaries=main_build.summaries,
        comparisons=main_build.comparisons,
        manifest=manifest,
        first_build=first_build,
    )
