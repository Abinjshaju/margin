"""Score each dataset document once at its best returned chunk rank."""

from typing import TypedDict

from evals.metrics import mrr_at, ndcg_at, recall_at
from evals.records import Question
from evals.setups import SETUPS
from margin.services.search import SearchResult


class InvalidRun(RuntimeError):
    pass


class QuestionRow(TypedDict):
    kind: str
    question_id: str
    type: str
    setup: str
    metrics: dict[str, float]
    distinct_documents: int
    reranked: bool | None
    candidate_count: int
    ranked_document_ids: list[str]
    expected_document_ids: list[str]


def validate_reranking(result: SearchResult, setup: str) -> None:
    if SETUPS[setup].rerank and len(result.items) > 1 and result.reranked is not True:
        raise InvalidRun("Reranking failed; evaluation is invalid and no summary will be written")


def score_question(question: Question, setup: str, result: SearchResult) -> QuestionRow:
    validate_reranking(result, setup)
    ranked = list(dict.fromkeys(item["document_id"] for item in result.items))
    return QuestionRow(
        kind="question",
        question_id=question.id,
        type=question.type,
        setup=setup,
        metrics={
            "recall@5": recall_at(ranked, question.expected_doc_ids, 5),
            "recall@25": recall_at(ranked, question.expected_doc_ids, 25),
            "mrr@10": mrr_at(ranked, question.expected_doc_ids, 10),
            "ndcg@10": ndcg_at(ranked, question.expected_doc_ids, 10),
        },
        distinct_documents=len(ranked),
        reranked=result.reranked,
        candidate_count=len(result.items),
        ranked_document_ids=ranked,
        expected_document_ids=list(question.expected_doc_ids),
    )
