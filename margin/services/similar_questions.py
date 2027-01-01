"""Decide whether two questions ask for the same thing. When in doubt, they don't."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from operator import mul

_WORD = re.compile(r"[^\W_]+(?:['’.,:/_-][^\W_]+)*")
# Vectors place opposites close together, so questions differing in one of these never match.
_DECISIVE_WORDS = (
    "not no never none without except excluding only all any both neither either "
    "before after since until first last previous next current former old new latest earliest "
    "minimum maximum min max least most more less fewer highest lowest higher lower above below "
    "increase decrease increased decreased gain loss start end begin finish open close "
    "allowed forbidden required optional include exclude includes excludes enable disable "
    "enabled disabled accept reject approve deny internal external public private "
    "today yesterday tomorrow daily weekly monthly quarterly yearly annual "
    "who whom whose when where why which how many much long often "
    "one two three four five six seven eight nine ten cannot"
)
_DECISIVE = frozenset(_DECISIVE_WORDS.split())


def _specifics(question: str) -> frozenset[str]:
    """Numbers, names, codes and decisive words."""
    words = _WORD.findall(question)
    found = set()
    for position, word in enumerate(words):
        folded = word.casefold()
        is_name = position > 0 and word != folded
        if any(ch.isdigit() for ch in word) or is_name or folded in _DECISIVE:
            found.add(folded)
        if folded.endswith(("n't", "n’t")):
            found.add("not")
    return frozenset(found)


def same_specifics(first: str, second: str) -> bool:
    return _specifics(first) == _specifics(second)


def _dot(first: Sequence[float], second: Sequence[float]) -> float:
    return float(sum(map(mul, first, second)))


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second):
        return 0.0
    size = math.sqrt(_dot(first, first) * _dot(second, second))
    return _dot(first, second) / size if size else 0.0
