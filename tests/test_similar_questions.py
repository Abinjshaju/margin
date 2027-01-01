"""A stored answer may serve another question only if both surely ask the same."""

from __future__ import annotations

import pytest

from margin.services.query_vectors import QueryVectors
from margin.services.similar_questions import cosine, same_key_words


@pytest.mark.parametrize(
    "first, second",
    [
        ("How many leave days do pickers get?", "how many leave days does a picker have"),
        ("When does Project Apollo launch?", "When is the launch of Project Apollo?"),
        ("What's the refund policy?", "Explain the refund policy"),
        ("Who can approve travel expenses", "Who may approve a travel expense?"),
    ],
)
def test_rewordings_match(first: str, second: str) -> None:
    assert same_key_words(first, second)


@pytest.mark.parametrize(
    "first, second",
    [
        ("What was revenue in 2024?", "What was revenue in 2025?"),
        ("Does error E-401 retry?", "Does error E-403 retry?"),
        ("What does Anna own?", "What does Ben own?"),
        ("Is travel covered?", "Is travel not covered?"),
        ("Who can approve it?", "Who can't approve it?"),
        ("What is the minimum notice?", "What is the maximum notice?"),
        ("How many days of paid leave are there?", "How many days of sick leave are there?"),
        ("What is the refund policy?", "What is the refund policy for partners?"),
        ("Does Anna report to Ben?", "Does Ben report to Anna?"),
        ("Who approves refunds?", "When are refunds approved?"),
        ("What happened before the outage?", "What happened after the outage?"),
    ],
)
def test_questions_that_only_look_alike_do_not(first: str, second: str) -> None:
    assert not same_key_words(first, second)


def test_cosine() -> None:
    assert cosine([1, 0], [2, 0]) == pytest.approx(1)
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([0, 0], [1, 1]) == 0
    assert cosine([1], [1, 1]) == 0, "vectors of different models never match"


def test_question_vectors_are_kept_per_model_and_the_oldest_go_first() -> None:
    vectors = QueryVectors(limit=2)
    vectors.put("one", "a", [1.0])
    assert vectors.get("two", "a") is None
    vectors.put("one", "b", [2.0])
    assert vectors.get("one", "a") == [1.0]
    vectors.put("one", "c", [3.0])
    assert vectors.get("one", "b") is None
    assert vectors.get("one", "a") == [1.0]
    vectors.resize(0)
    assert vectors.get("one", "a") is None
