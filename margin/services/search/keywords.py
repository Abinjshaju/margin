"""Keyword matching rules, independent of stored text and embeddings."""


def keyword_tokens(text: str) -> list[str]:
    return text.lower().split()
