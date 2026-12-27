"""Bounded Parquet reads and text selection from a deterministic sample plan."""

import heapq
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from evals.dataset.sampling import SamplePlan
from evals.records import Document, Question, SourceInventory

BATCH_ROWS = 4096
QUESTION_COLUMNS = [
    "question_id",
    "question_type",
    "question",
    "expected_doc_ids",
    "gold_answer",
    "answer_facts",
]


def _rows(path: Path, columns: list[str]) -> Iterator[dict[str, Any]]:
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=columns):
            yield from batch.to_pylist()


def read_questions(path: Path) -> list[Question]:
    questions = [
        Question(
            id=str(row["question_id"]),
            type=str(row["question_type"]),
            text=str(row["question"]),
            expected_doc_ids=tuple(str(doc) for doc in row["expected_doc_ids"]),
            gold_answer=str(row["gold_answer"] or ""),
            answer_facts=tuple(str(fact) for fact in row["answer_facts"]),
        )
        for row in _rows(path, QUESTION_COLUMNS)
    ]
    if len({question.id for question in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    return sorted(questions, key=lambda question: question.id)


def read_sources(path: Path, expected: set[str]) -> SourceInventory:
    sources: dict[str, str] = {}
    repeated: set[str] = set()
    for row in _rows(path, ["doc_id", "source_type"]):
        doc, source = str(row["doc_id"]), str(row["source_type"])
        if doc in sources:
            repeated.add(doc)
            if doc in expected and sources[doc] != source:
                raise ValueError(f"Mixed sources for expected document ID: {doc}")
        else:
            sources[doc] = source
    eligible = {
        doc: source for doc, source in sources.items() if doc not in repeated or doc in expected
    }
    return SourceInventory(eligible, tuple(sorted(repeated)))


def _row_text(title: str, content: str) -> str:
    return "\n\n".join(part for part in (title, content) if part.strip())


def _document(row: dict[str, Any], source: str) -> Document:
    title, content = str(row["title"] or ""), str(row["content"] or "")
    return Document(
        str(row["doc_id"]),
        source,
        title,
        _row_text(title, content),
    )


def select_documents(path: Path, plan: SamplePlan) -> list[Document]:
    expected_counts = Counter(plan.sources[doc] for doc in plan.expected)
    capacities = {source: quota - expected_counts[source] for source, quota in plan.quotas.items()}
    heaps: dict[str, list[tuple[int, str, Document]]] = {source: [] for source in capacities}
    required: dict[str, list[tuple[str, str]]] = {}
    for row in _rows(path, ["doc_id", "title", "content"]):
        doc = str(row["doc_id"])
        if doc not in plan.sources:
            continue
        source = plan.sources[doc]
        if doc in plan.expected:
            required.setdefault(doc, []).append(
                (str(row["title"] or ""), str(row["content"] or ""))
            )
            continue
        capacity, heap = capacities[source], heaps[source]
        if capacity == 0:
            continue
        priority = plan.priorities[doc]
        if len(heap) == capacity and priority > -heap[0][0]:
            continue
        document = _document(row, source)
        if not document.text:
            continue
        entry = (-priority, doc, document)
        if len(heap) < capacity:
            heapq.heappush(heap, entry)
        else:
            heapq.heapreplace(heap, entry)
    return _finish_selection(plan, capacities, heaps, required)


def _finish_selection(
    plan: SamplePlan,
    capacities: dict[str, int],
    heaps: dict[str, list[tuple[int, str, Document]]],
    required: dict[str, list[tuple[str, str]]],
) -> list[Document]:
    if required.keys() != plan.expected:
        raise ValueError("Expected documents missing in text pass")
    for source, capacity in capacities.items():
        if len(heaps[source]) != capacity:
            raise ValueError(f"Not enough nonempty filler documents for source {source}")
    expected = [_merge_expected(doc, plan.sources[doc], rows) for doc, rows in required.items()]
    documents = [*expected, *(entry[2] for heap in heaps.values() for entry in heap)]
    return sorted(documents, key=lambda document: document.id)


def _merge_expected(doc: str, source: str, rows: list[tuple[str, str]]) -> Document:
    ordered = sorted(rows)
    texts = [_row_text(title, content) for title, content in ordered]
    return Document(doc, source, ordered[0][0], "\n\n".join(text for text in texts if text))
