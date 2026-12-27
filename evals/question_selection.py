"""Deterministic type-balanced question selection for held-out answer evaluation."""

import random
from collections import defaultdict
from collections.abc import Sequence

from evals.config import DEFAULT_SEED
from evals.records import Question

ANSWER_QUESTION_COUNT = 100


def select_balanced_questions(
    questions: Sequence[Question],
    target: int = ANSWER_QUESTION_COUNT,
    seed: int = DEFAULT_SEED,
) -> list[Question]:
    """Select a deterministic type-balanced subset, redistributing exhausted types evenly."""
    by_type: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        by_type[question.type].append(question)
    rng = random.Random(seed)
    pools: dict[str, list[Question]] = {}
    for kind in sorted(by_type):
        ordered = sorted(by_type[kind], key=lambda item: item.id)
        rng.shuffle(ordered)
        pools[kind] = ordered

    counts = {kind: 0 for kind in pools}
    remaining = min(target, len(questions))
    while remaining > 0:
        active = [kind for kind in pools if counts[kind] < len(pools[kind])]
        if not active:
            break
        share, extra = divmod(remaining, len(active))
        if share == 0:
            for kind in active[:extra]:
                counts[kind] += 1
            break
        added = 0
        for kind in active:
            take = min(share, len(pools[kind]) - counts[kind])
            counts[kind] += take
            added += take
        remaining -= added

    selected = [item for kind in pools for item in pools[kind][: counts[kind]]]
    return sorted(selected, key=lambda item: item.id)
