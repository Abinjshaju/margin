"""Decide whether two questions ask for the same thing. When in doubt, they don't."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from operator import mul

_WORD = re.compile(r"[^\W_]+(?:['’.,:/_-][^\W_]+)*")
# Words that only carry the sentence. Anything not listed here counts as part of the question, so
# a word missing from this list costs a match but never causes a wrong one.
_FILLER_WORDS = (
    "a an the this that these those i we you they it he she me us our your their my its "
    "is are was were be been being am do does did done has have had "
    "can could will would shall should may might must "
    "of for in on at to from by with about into as and or "
    "get gets got find found tell show give explain describe know please there here "
    "what what's whats then so just"
)
_FILLERS = frozenset(_FILLER_WORDS.split())


def _stem(word: str) -> str:
    """Join singular and plural; short words and codes stay as they are."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _key_words(question: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """The words that carry the meaning, and the names and numbers in the order they appear."""
    words = _WORD.findall(question)
    key_words = frozenset(_stem(w.casefold()) for w in words if w.casefold() not in _FILLERS)
    named = tuple(
        word.casefold()
        for position, word in enumerate(words)
        if any(ch.isdigit() for ch in word) or (position > 0 and word != word.casefold())
    )
    return key_words, named


def same_key_words(first: str, second: str) -> bool:
    """Vectors place "paid leave" next to "sick leave", so the words themselves must agree."""
    return _key_words(first) == _key_words(second)


def _dot(first: Sequence[float], second: Sequence[float]) -> float:
    return float(sum(map(mul, first, second)))


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second):
        return 0.0
    size = math.sqrt(_dot(first, first) * _dot(second, second))
    return _dot(first, second) / size if size else 0.0
