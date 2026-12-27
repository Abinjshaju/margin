"""Keyword matching rules, independent of stored text and embeddings."""

import re

from margin.services.search.config import RetrievalConfig, TokenizerMode

_WORDS = re.compile(r"[^\W_]+(?:[-._/][^\W_]+)*")
_PARTS = re.compile(r"[-._/]")
# Join 3-digit thousands groups (e.g. "1,092, up"), not lists or uneven groups like "1,2,3".
_THOUSANDS = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?!,?\d)")


def keyword_tokens(text: str, mode: TokenizerMode) -> list[str]:
    if mode not in RetrievalConfig.TOKENIZER_OPTIONS:
        raise ValueError(f"Unsupported tokenizer: {mode}")
    if mode == "whitespace":
        return text.lower().split()
    normalized = _THOUSANDS.sub(lambda match: match.group().replace(",", ""), text.lower())
    tokens: list[str] = []
    for word in _WORDS.findall(normalized):
        tokens.append(word)
        parts = _PARTS.split(word)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens
