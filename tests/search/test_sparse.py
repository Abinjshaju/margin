"""Unit tests for BM25-weighted sparse vectors and BLAKE2b term IDs."""

from __future__ import annotations

import pytest

from margin.services.search import sparse
from margin.services.search.sparse import sparse_document, sparse_query, term_id


def test_term_ids_are_stable() -> None:
    assert term_id("revenue") == 1414050070
    assert term_id("fern-3") == 458671636
    assert term_id("margin") == 1052539432


def test_weights_are_bm25_term_weights_with_a_fixed_average_length() -> None:
    tokens = ["revenue", "revenue", "margin", "grew", "strongly", "in", "north", "america"]
    vector = sparse_document(" ".join(tokens))
    weights = dict(zip(vector.indices, vector.values, strict=True))

    length_factor = 1.5 * (1 - 0.75 + 0.75 * len(tokens) / 345)
    assert weights[term_id("revenue")] == pytest.approx(2 * 2.5 / (2 + length_factor))
    assert weights[term_id("margin")] == pytest.approx(1 * 2.5 / (1 + length_factor))
    assert vector.indices == sorted(vector.indices)


def test_a_repeated_question_word_counts_twice() -> None:
    query = sparse_query("Revenue revenue margin")
    assert dict(zip(query.indices, query.values, strict=True)) == {
        term_id("revenue"): 2.0,
        term_id("margin"): 1.0,
    }


def test_empty_and_colliding_term_ids(monkeypatch) -> None:
    empty_doc = sparse_document("   \t\n  ")
    assert empty_doc.indices == [] and empty_doc.values == []
    empty_q = sparse_query("")
    assert empty_q.indices == [] and empty_q.values == []

    monkeypatch.setattr(sparse, "term_id", lambda _tok: 42)
    collided = sparse_document("alpha beta")
    assert collided.indices == [42]
    assert len(collided.values) == 1 and collided.values[0] > 0.0
