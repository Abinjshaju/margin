"""Immutable evaluation records from the pinned public dataset."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    expected_doc_ids: tuple[str, ...]
    gold_answer: str
    answer_facts: tuple[str, ...]


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    title: str
    text: str


@dataclass(frozen=True)
class SourceInventory:
    sources: dict[str, str]
    repeated_ids: tuple[str, ...]
