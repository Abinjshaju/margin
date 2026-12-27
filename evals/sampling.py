"""Stable source quotas and seeded candidate priorities, without document text."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from evals.records import Question

DEFAULT_SEED = 20261227


def largest_remainder(total: int, weights: dict[str, int]) -> dict[str, int]:
    denominator = sum(weights.values())
    if denominator == 0:
        if total:
            raise ValueError("Not enough documents to fill the sample")
        return {source: 0 for source in weights}
    exact = {source: Fraction(total * weight, denominator) for source, weight in weights.items()}
    quotas = {source: value.numerator // value.denominator for source, value in exact.items()}
    order = sorted(weights, key=lambda source: (-(exact[source] - quotas[source]), source))
    for source in order[: total - sum(quotas.values())]:
        quotas[source] += 1
    return quotas


def source_quotas(counts: dict[str, int], expected: Counter[str], size: int) -> dict[str, int]:
    quotas = largest_remainder(size, counts)
    for source in quotas:
        quotas[source] = max(quotas[source], expected[source])
    excess = sum(quotas.values()) - size
    while excess:
        donors = {
            source: counts[source] for source in sorted(counts) if quotas[source] > expected[source]
        }
        reductions = largest_remainder(excess, donors)
        for source, reduction in reductions.items():
            taken = min(reduction, quotas[source] - expected[source])
            quotas[source] -= taken
            excess -= taken
    return quotas


@dataclass(frozen=True)
class SamplePlan:
    sources: dict[str, str]
    expected: frozenset[str]
    quotas: dict[str, int]
    priorities: dict[str, int]


def plan_sample(sources: dict[str, str], expected: set[str], size: int, seed: int) -> SamplePlan:
    if size < len(expected):
        raise ValueError("sample_size cannot be smaller than the expected document count")
    if size < 1 or size > len(sources):
        raise ValueError("sample_size must be positive and no larger than the corpus")
    if missing := expected - sources.keys():
        raise ValueError(f"Missing expected documents: {', '.join(sorted(missing))}")
    counts = Counter(sources.values())
    expected_counts = Counter(sources[doc] for doc in expected)
    quotas = source_quotas(dict(counts), expected_counts, size)
    by_source: dict[str, list[str]] = defaultdict(list)
    for doc in sorted(sources):
        if doc not in expected:
            by_source[sources[doc]].append(doc)
    rng = random.Random(seed)
    priorities = {}
    for source in sorted(by_source):
        rng.shuffle(by_source[source])
        priorities.update({doc: position for position, doc in enumerate(by_source[source])})
    return SamplePlan(sources, frozenset(expected), quotas, priorities)


def split_questions(questions: list[Question], seed: int) -> dict[str, list[str]]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for question in questions:
        by_type[question.type].append(question.id)
    rng = random.Random(seed)
    tuning, heldout = [], []
    for kind in sorted(by_type):
        ids = sorted(by_type[kind])
        if len(ids) % 5:
            raise ValueError(f"Question type {kind} cannot split exactly 40%/60%")
        rng.shuffle(ids)
        boundary = len(ids) * 2 // 5
        tuning.extend(ids[:boundary])
        heldout.extend(ids[boundary:])
    return {"tuning": sorted(tuning), "heldout": sorted(heldout)}
