import time

import pytest

from evals.metrics import mrr_at, ndcg_at, paired_bootstrap, recall_at


def test_document_metrics_match_hand_worked_example() -> None:
    ranked = ["a", "b", "c"]
    expected = {"b", "x"}
    assert recall_at(ranked, expected, 5) == 0.5
    assert mrr_at(ranked, expected, 10) == 0.5
    assert ndcg_at(ranked, expected, 10) == pytest.approx(0.6309297536 / 1.6309297536)


@pytest.mark.parametrize("metric", [recall_at, mrr_at, ndcg_at])
def test_metrics_respect_cutoff_empty_rankings_and_perfect_results(metric) -> None:
    assert metric(["a", "b"], {"b"}, 1) == 0.0
    assert metric([], {"b"}, 5) == 0.0
    assert metric(["a", "b"], {"a", "b"}, 2) == 1.0


@pytest.mark.parametrize("metric", [recall_at, mrr_at, ndcg_at])
def test_metrics_refuse_unscorable_questions_and_duplicate_documents(metric) -> None:
    with pytest.raises(ValueError, match="expected"):
        metric(["a"], set(), 5)
    with pytest.raises(ValueError, match="duplicate"):
        metric(["a", "b", "a"], {"a"}, 1)
    with pytest.raises(ValueError, match="positive"):
        metric(["a"], {"a"}, 0)


def test_bootstrap_is_paired_and_identical_values_give_zero() -> None:
    assert paired_bootstrap([0.2, 0.8, 0.4], [0.2, 0.8, 0.4]) == (0.0, 0.0, 0.0)
    assert paired_bootstrap([0.0, 1.0, 2.0], [2.0, 3.0, 4.0]) == (2.0, 2.0, 2.0)


def test_bootstrap_has_reproducible_percentile_bounds() -> None:
    result = paired_bootstrap([0.0, 0.0], [1.0, 3.0], samples=1000, seed=7)
    assert result == (2.0, 1.0, 3.0)
    assert paired_bootstrap([0.0, 0.0], [1.0, 3.0], samples=1000, seed=7) == result


@pytest.mark.parametrize("before,after", [([], []), ([0.0], []), ([0.0], [0.0, 1.0])])
def test_bootstrap_refuses_empty_or_unpaired_inputs(before, after) -> None:
    with pytest.raises(ValueError):
        paired_bootstrap(before, after)


def test_default_bootstrap_handles_300_questions_in_a_few_seconds() -> None:
    before = [index / 300 for index in range(300)]
    after = [value + (0.1 if index % 2 else -0.05) for index, value in enumerate(before)]
    started = time.perf_counter()
    mean, low, high = paired_bootstrap(before, after)
    assert mean == pytest.approx(0.025)
    assert low <= mean <= high
    assert time.perf_counter() - started < 5.0
