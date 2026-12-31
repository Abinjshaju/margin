"""Document-ranked retrieval scores and paired percentile bootstrap intervals."""

import math
import random
from collections.abc import Collection, Sequence
from statistics import fmean

from evals.config import DEFAULT_SEED

RETRIEVAL_METRICS: tuple[str, ...] = ("recall@5", "recall@25", "mrr@10", "ndcg@10")


def _relevance(ranked: Sequence[str], expected: Collection[str], k: int) -> set[str]:
    if not expected:
        raise ValueError("expected documents must not be empty")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked documents contain duplicates")
    if k < 1:
        raise ValueError("k must be positive")
    return set(expected)


def recall_at(ranked: Sequence[str], expected: Collection[str], k: int) -> float:
    relevant = _relevance(ranked, expected, k)
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at(ranked: Sequence[str], expected: Collection[str], k: int) -> float:
    relevant = _relevance(ranked, expected, k)
    return next(
        (1 / position for position, doc in enumerate(ranked[:k], 1) if doc in relevant), 0.0
    )


def ndcg_at(ranked: Sequence[str], expected: Collection[str], k: int) -> float:
    relevant = _relevance(ranked, expected, k)
    actual = sum(
        1 / math.log2(position + 2) for position, doc in enumerate(ranked[:k]) if doc in relevant
    )
    ideal = sum(1 / math.log2(position + 2) for position in range(min(k, len(relevant))))
    return actual / ideal


def _percentile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(
    before: Sequence[float], after: Sequence[float], samples: int = 10_000, seed: int = DEFAULT_SEED
) -> tuple[float, float, float]:
    """Return mean(after - before) and its paired 95% percentile interval."""
    if not before or len(before) != len(after):
        raise ValueError("before and after must be nonempty and equally sized")
    if samples < 1:
        raise ValueError("samples must be positive")
    differences = [new - old for old, new in zip(before, after, strict=True)]
    rng = random.Random(seed)
    # Resampling differences preserves each question's pairing without two gathers.
    estimates = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return fmean(differences), _percentile(estimates, 0.025), _percentile(estimates, 0.975)
