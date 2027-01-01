"""Access groups: which documents of a library a key may see."""

from __future__ import annotations

import re
from collections.abc import Iterable

from margin.errors import Forbidden, InvalidRequest

# The group of documents shared with the whole library, and of keys made without groups.
SHARED_GROUP = "library"
MAX_GROUPS = 16
_GROUP = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def clean_groups(groups: Iterable[str]) -> tuple[str, ...]:
    """Return the groups sorted and without repeats, so equal sets are equal values."""
    cleaned = tuple(sorted({group.strip() for group in groups}))
    if not cleaned or len(cleaned) > MAX_GROUPS:
        raise InvalidRequest(f"access needs between 1 and {MAX_GROUPS} groups")
    if not all(_GROUP.fullmatch(group) for group in cleaned):
        raise InvalidRequest(
            "An access group is up to 64 lowercase letters, digits, '-' or '_', "
            "starting with a letter or digit"
        )
    return cleaned


def groups_for_upload(asked: Iterable[str] | None, held: tuple[str, ...]) -> tuple[str, ...]:
    """Decide who may see a new document.

    A key with several groups must say which it means: guessing could show a restricted
    document to the whole library.
    """
    if asked is None:
        if len(held) > 1:
            raise InvalidRequest(
                "This key has several access groups, so the upload must name its own with 'access'"
            )
        return held
    groups = clean_groups(asked)
    if not set(groups) <= set(held):
        raise Forbidden("This key can only use its own access groups")
    return groups
