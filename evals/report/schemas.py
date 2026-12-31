"""Pydantic schemas for committed evaluation summaries and comparisons."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.metrics import RETRIEVAL_METRICS


class _InputModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class MachineInfo(_InputModel):
    chip: str | None = None
    memory_bytes: int | float | None = None


class SearchModels(_InputModel):
    embedding: str
    reranker: str


class SearchSettings(_InputModel):
    split: str
    variant: str
    chunking: str
    tokenizer: str
    partial: bool = False
    passages: int | None = None


class AnswerSettings(SearchSettings):
    expand: bool | None = None
    steps: bool | None = None
    questions: str | None = None
    prompt_tokens: int | None = None


class SearchProvenance(_InputModel):
    commit: str
    dataset_revision: str
    sample_hash: str
    sample_text_hash: str | None = None
    provider_fingerprint: str | None = None
    models: SearchModels
    settings: SearchSettings
    machine: MachineInfo | None = None
    fingerprint: str | None = None


class CompareProvenance(SearchProvenance):
    fingerprint: str = Field(min_length=1)


class MetricMeans(_InputModel):
    recall_5: float = Field(alias="recall@5")
    recall_25: float = Field(alias="recall@25")
    mrr_10: float = Field(alias="mrr@10")
    ndcg_10: float = Field(alias="ndcg@10")
    passage_recall_5: float | None = Field(default=None, alias="passage_recall@5")

    def as_dict(self) -> dict[str, float]:
        values = {
            "recall@5": float(self.recall_5),
            "recall@25": float(self.recall_25),
            "mrr@10": float(self.mrr_10),
            "ndcg@10": float(self.ndcg_10),
        }
        if self.passage_recall_5 is not None:
            values["passage_recall@5"] = float(self.passage_recall_5)
        return values


class TypeBreakdown(_InputModel):
    question_count: int
    means: MetricMeans


class SetupMetrics(_InputModel):
    question_count: int
    means: MetricMeans
    by_type: dict[str, TypeBreakdown] = Field(default_factory=dict)


class SearchSetups(_InputModel):
    keyword: SetupMetrics | None = None
    dense: SetupMetrics | None = None
    hybrid: SetupMetrics | None = None
    hybrid_rerank: SetupMetrics = Field(alias="hybrid-rerank")


class StageLatency(_InputModel):
    p50: float
    p95: float


class SpeedSummary(_InputModel):
    stages_ms: dict[str, StageLatency]


class SearchSummary(_InputModel):
    status: Literal["complete"]
    question_count: int
    provenance: SearchProvenance
    setups: SearchSetups
    speed: SpeedSummary


class AnswerModels(_InputModel):
    embedding: str | None = None
    reranker: str | None = None
    chat: str | None = None
    answer: str | None = None

    @model_validator(mode="after")
    def _require_chat_or_answer(self) -> "AnswerModels":
        if not (self.chat or self.answer):
            raise ValueError("models must include 'chat' or 'answer'")
        return self


class AnswerTokens(_InputModel):
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_prompt_tokens: float
    mean_completion_tokens: float


class AnswerCitations(_InputModel):
    answers_with_citations: int
    expected_citations: int
    expected_citation_rate: float
    total_valid_citations: int
    total_invalid_citations: int


class AnswerTiming(_InputModel):
    mean_seconds: float
    p50_seconds: float
    p95_seconds: float
    total_seconds: float


class AnswerProvenance(_InputModel):
    commit: str | None = None
    dataset_revision: str
    sample_hash: str
    sample_text_hash: str | None = None
    prompt_sha256: str | None = None
    context_limit: int | None = None
    provider_fingerprint: str | None = None
    chat_provider_fingerprint: str | None = None
    fingerprint: str | None = None
    models: AnswerModels
    settings: AnswerSettings


class AnswerSummary(_InputModel):
    status: Literal["complete"]
    question_count: int
    failed_count: int | None = None
    plan_failures: int | None = None
    by_type: dict[str, int] = Field(default_factory=dict)
    provenance: AnswerProvenance
    tokens: AnswerTokens
    citations: AnswerCitations | None = None
    timing: AnswerTiming | None = None
    mean_passage_chars: float | None = None


class GradeProvenance(_InputModel):
    judge_model: str
    before_variant: str | None = None
    after_variant: str | None = None
    before_fingerprint: str | None = None
    after_fingerprint: str | None = None
    dataset_revision: str | None = None
    sample_hash: str | None = None
    sample_text_hash: str | None = None
    prompt_sha256: str | None = None
    context_limit: int | None = None
    models: AnswerModels | None = None


class GradeTypeStats(_InputModel):
    question_count: int
    graded_count: int
    failed_count: int
    correct_rate: float
    mean_completeness: float | None = None
    correct_refusal_rate: float | None = None
    wrong_refusal_rate: float | None = None
    correct_refusals: int = 0
    wrong_refusals: int = 0


class GradeVariantStats(_InputModel):
    question_count: int
    graded_count: int
    failed_count: int
    correct_rate: float
    mean_completeness: float | None = None
    correct_refusal_rate: float | None = None
    wrong_refusal_rate: float | None = None
    correct_refusals: int = 0
    wrong_refusals: int = 0
    by_type: dict[str, GradeTypeStats] = Field(default_factory=dict)


ThreeFloats = tuple[float, float, float]


class PairedDifferences(_InputModel):
    paired_count: int | None = None
    correct: ThreeFloats | None = None
    completeness: ThreeFloats | None = None
    wrong_refusal: ThreeFloats | None = None


class GradesSummary(_InputModel):
    status: Literal["complete"]
    provenance: GradeProvenance
    variants: dict[str, GradeVariantStats]
    paired_differences: PairedDifferences = Field(default_factory=PairedDifferences)


class AgreementDimension(_InputModel):
    agreement_rate: float
    cohens_kappa: float


class AgreementSummary(_InputModel):
    status: Literal["complete"]
    judge_model: str
    count: int
    correct: AgreementDimension
    declined: AgreementDimension


class IntervalMetrics(_InputModel):
    mean_diff: float
    ci_low: float
    ci_high: float


class CompareSetup(_InputModel):
    question_count: int
    metrics: dict[str, IntervalMetrics]

    @model_validator(mode="after")
    def _require_retrieval_metrics(self) -> "CompareSetup":
        for metric in RETRIEVAL_METRICS:
            if metric not in self.metrics:
                raise ValueError(f"missing required metric {metric!r}")
        return self


class CompareSetups(_InputModel):
    hybrid_rerank: CompareSetup = Field(alias="hybrid-rerank")


class CompareSummary(_InputModel):
    status: Literal["complete"]
    split: str
    before: str
    after: str
    before_provenance: CompareProvenance
    after_provenance: CompareProvenance
    setups: CompareSetups
