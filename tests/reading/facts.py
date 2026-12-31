"""The frozen rule for whether a reader found a fixture fact, shared by tests and scripts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MAX_TABLE_GAP = 200


def _normalize(text: str) -> str:
    return " ".join(text.split())


def fact_found(fact: Mapping[str, Any], pages: Mapping[int, str]) -> bool:
    """Return whether a fact appears on its page; a table value must follow its label closely."""
    text = _normalize(pages.get(int(fact["page"]), ""))
    fact_text = _normalize(str(fact["text"]))
    if fact["kind"] != "table":
        return fact_text in text
    label, separator, value = fact_text.partition(" | ")
    label_index = text.find(label)
    if not separator or label_index < 0:
        return False
    label_end = label_index + len(label)
    value_index = text.find(value, label_end)
    return value_index >= 0 and value_index - label_end <= MAX_TABLE_GAP
