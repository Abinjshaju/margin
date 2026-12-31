"""Untruncated FlashRank token counts and exact text prefixes."""

import logging
from collections.abc import Callable
from functools import cache

from tokenizers import Tokenizer

from margin.services.ranker import get_flashrank_ranker

logger = logging.getLogger(__name__)


@cache
def load_tokenizer() -> Tokenizer:
    """Raise on initialization failure; never alter the ranker's tokenizer."""
    tokenizer = Tokenizer.from_str(get_flashrank_ranker().tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


@cache
def _optional_tokenizer(loader: Callable[[], Tokenizer]) -> Tokenizer | None:
    try:
        return loader()
    except Exception:
        # App chunking must work even when model initialization/download fails.
        logger.warning("Tokenizer unavailable; using two characters per token", exc_info=True)
        return None


def token_spans(text: str) -> list[tuple[int, int]]:
    tokenizer = _optional_tokenizer(load_tokenizer)
    if tokenizer is None:
        return [(start, min(start + 2, len(text))) for start in range(0, len(text), 2)]
    spans: list[tuple[int, int]] = []
    for start, end in tokenizer.encode(text, add_special_tokens=False).offsets:
        # WordPiece collapses words over 100 characters into one [UNK]; bound
        # those spans conservatively so huge words cannot bypass chunk limits.
        if end - start > 100:
            spans.extend((offset, min(offset + 2, end)) for offset in range(start, end, 2))
        else:
            spans.append((start, end))
    return spans


def count_tokens(text: str) -> int:
    return len(token_spans(text))


def shorten(text: str, max_tokens: int) -> str:
    """Return an exact prefix, checking again when a cut changes tokenization."""
    if max_tokens <= 0:
        return ""
    spans = token_spans(text)
    while len(spans) > max_tokens:
        end = min(spans[max_tokens - 1][1], len(text) - 1)
        text = text[:end]
        spans = token_spans(text)
    return text
