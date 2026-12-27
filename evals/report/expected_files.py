"""Single table of expected Stage 1 summary and comparison files."""

from dataclasses import dataclass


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
