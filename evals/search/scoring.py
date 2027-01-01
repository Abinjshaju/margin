"""Collapse repeated chunks per document for document metrics; record raw passage order."""

from typing import TypedDict

from evals.errors import InvalidRun
from evals.metrics import mrr_at, ndcg_at, recall_at
from evals.records import Question
from evals.setups import SETUPS
from margin.services.search import SearchResult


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
    passage_document_ids: list[str]
    expected_document_ids: list[str]


def validate_reranking(result: SearchResult, setup: str) -> None:
    if result.keyword_only:
        raise InvalidRun("The embedding model was down; evaluation is invalid")
    if SETUPS[setup].rerank and len(result.items) > 1 and result.reranked is not True:
        raise InvalidRun("Reranking failed; evaluation is invalid and no summary will be written")


def score_question(question: Question, setup: str, result: SearchResult) -> QuestionRow:
    validate_reranking(result, setup)
    passage_doc_ids = [item["document_id"] for item in result.items]
    ranked = list(dict.fromkeys(passage_doc_ids))
    expected_set = set(question.expected_doc_ids)
    passage_recall_5 = len(set(passage_doc_ids[:5]) & expected_set) / len(expected_set)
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
            "passage_recall@5": passage_recall_5,
        },
        distinct_documents=len(ranked),
        reranked=result.reranked,
        candidate_count=len(result.items),
        ranked_document_ids=ranked,
        passage_document_ids=passage_doc_ids,
        expected_document_ids=list(question.expected_doc_ids),
    )
