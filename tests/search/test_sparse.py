"""Unit tests for BM25-weighted sparse vectors and BLAKE2b term IDs."""

from __future__ import annotations

import math
from collections import Counter

from rank_bm25 import BM25Okapi

from margin.services.search import sparse
from margin.services.search.keywords import keyword_tokens
from margin.services.search.sparse import sparse_document, sparse_query, term_id


def test_term_ids_are_stable() -> None:
    assert term_id("revenue") == 1414050070
    assert term_id("fern-3") == 458671636
    assert term_id("margin") == 1052539432


def test_sparse_scores_match_bm25_order_on_a_small_corpus() -> None:
    docs = [
        "revenue revenue margin grew strongly in north america",
        "revenue fell slightly in europe",
        "operating margin stabilized",
        "factory equipment maintenance schedule",
        "warehouse logistics and safety checklist",
    ]
    question = "revenue margin"

    tokenized = [keyword_tokens(doc, "whitespace") for doc in docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(keyword_tokens(question, "whitespace"))
    bm25_order = sorted(range(len(docs)), key=lambda i: bm25_scores[i], reverse=True)

    # Simulate Qdrant IDF over the same corpus: ln((N - df + 0.5) / (df + 0.5) + 1)
    n_docs = len(docs)
    df: Counter[int] = Counter()
    doc_vecs = [sparse_document(doc) for doc in docs]
    for vec in doc_vecs:
        for idx in vec.indices:
            df[idx] += 1

    q_vec = sparse_query(question)
    q_map = dict(zip(q_vec.indices, q_vec.values, strict=True))
    sparse_scores = []
    for vec in doc_vecs:
        score = 0.0
        for idx, val in zip(vec.indices, vec.values, strict=True):
            if idx in q_map:
                idf = math.log((n_docs - df[idx] + 0.5) / (df[idx] + 0.5) + 1.0)
                score += val * q_map[idx] * idf
        sparse_scores.append(score)

    sparse_order = sorted(range(len(docs)), key=lambda i: sparse_scores[i], reverse=True)
    assert sparse_order[:3] == bm25_order[:3]


def test_empty_and_colliding_term_ids(monkeypatch) -> None:
    empty_doc = sparse_document("   \t\n  ")
    assert empty_doc.indices == [] and empty_doc.values == []
    empty_q = sparse_query("")
    assert empty_q.indices == [] and empty_q.values == []

    monkeypatch.setattr(sparse, "term_id", lambda _tok: 42)
    collided = sparse_document("alpha beta")
    assert collided.indices == [42]
    assert len(collided.values) == 1 and collided.values[0] > 0.0
