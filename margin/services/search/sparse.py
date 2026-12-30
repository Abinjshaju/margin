"""BM25-weighted sparse vectors and 32-bit BLAKE2b term IDs for Qdrant."""

from __future__ import annotations

import hashlib
from collections import Counter

from qdrant_client.models import SparseVector

from margin.services.search.keywords import keyword_tokens

SPARSE_K1 = 1.5
SPARSE_B = 0.75
SPARSE_AVERAGE_LENGTH = 345.0


def term_id(token: str) -> int:
    """Hash a token to an unsigned 32-bit integer."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big", signed=False)


def sparse_document(text: str) -> SparseVector:
    """Compute BM25 document-side TF weights with fixed average length."""
    tokens = keyword_tokens(text, "whitespace")
    if not tokens:
        return SparseVector(indices=[], values=[])

    length = len(tokens)
    norm = 1.0 - SPARSE_B + SPARSE_B * (length / SPARSE_AVERAGE_LENGTH)
    counts = Counter(tokens)
    by_id: dict[int, float] = {}
    for token, tf in counts.items():
        weight = tf * (SPARSE_K1 + 1.0) / (tf + SPARSE_K1 * norm)
        tid = term_id(token)
        by_id[tid] = by_id.get(tid, 0.0) + weight

    ordered = sorted(by_id.items())
    return SparseVector(
        indices=[idx for idx, _ in ordered],
        values=[val for _, val in ordered],
    )


def sparse_query(text: str) -> SparseVector:
    """Compute query-side term counts matching rank_bm25."""
    tokens = keyword_tokens(text, "whitespace")
    if not tokens:
        return SparseVector(indices=[], values=[])

    by_id: dict[int, float] = {}
    for token in tokens:
        tid = term_id(token)
        by_id[tid] = by_id.get(tid, 0.0) + 1.0

    ordered = sorted(by_id.items())
    return SparseVector(
        indices=[idx for idx, _ in ordered],
        values=[val for _, val in ordered],
    )
