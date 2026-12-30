import asyncio
from unittest.mock import Mock

import pytest

from margin.services.search import ChromaBm25Index, RetrievalConfig, search
from margin.services.search.keywords import keyword_tokens


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Revenue?", ["revenue"]),
        ("FERN-3", ["fern-3", "fern", "3"]),
        ("v6.2", ["v6.2", "v6", "2"]),
        ("api/v2", ["api/v2", "api", "v2"]),
        ("API_v2", ["api_v2", "api", "v2"]),
        ("$1,092", ["1092"]),
        ("$1,092, up from $980", ["1092", "up", "from", "980"]),
        ("1,092,", ["1092"]),
        ("1,234,567, and", ["1234567", "and"]),
        ("(1,092)", ["1092"]),
        ("$1,092.50", ["1092.50", "1092", "50"]),
        ("1,234,567", ["1234567"]),
        ("1,2,3", ["1", "2", "3"]),
        ("café 中文 Привет", ["café", "中文", "привет"]),
        ("...FERN-3?!", ["fern-3", "fern", "3"]),
        ("_", []),
        ("???", []),
        (" \t\n", []),
        ("the running runners", ["the", "running", "runners"]),
        ("12,34", ["12", "34"]),
        ("a-b.c_d/e", ["a-b.c_d/e", "a", "b", "c", "d", "e"]),
    ],
)
def test_normalized_keyword_tokens_follow_the_matching_rules(text, expected) -> None:
    assert keyword_tokens(text, "normalized") == expected


@pytest.mark.parametrize("text", ["Revenue? FERN-3", " Café\n中文  API_v2\t", "??? _", ""])
def test_whitespace_tokens_match_the_original_expression_exactly(text) -> None:
    assert keyword_tokens(text, "whitespace") == text.lower().split()


def make_collection(documents):
    metadatas = [
        {"document_id": str(i), "filename": "test.pdf", "page": i + 1, "chunk_id": 0}
        for i in range(len(documents))
    ]
    collection = Mock()
    collection.get.return_value = {"documents": documents, "metadatas": metadatas}
    collection.count.return_value = len(documents)
    return collection


def _scope():
    from uuid import UUID

    from margin.scope import LibraryScope, SearchScope

    return SearchScope(
        library=LibraryScope(library_id=UUID("00000000-0000-0000-0000-000000000000"))
    )


def test_normalized_question_finds_revenue_through_keyword_search() -> None:
    collection = make_collection(["revenue grew", "cost fell", "profit rose"])
    normalized = ChromaBm25Index(collection, "normalized", document_id="0")
    whitespace = ChromaBm25Index(collection, "whitespace")
    assert asyncio.run(whitespace.keyword_search(_scope(), "Revenue?", 3)) == []
    result = asyncio.run(normalized.keyword_search(_scope(), "Revenue?", 3))
    assert [item["text"] for item in result] == ["revenue grew"]
    assert result[0]["page"] == 1
    collection.get.assert_called_with(
        include=["documents", "metadatas"], limit=5000, offset=0, where={"document_id": "0"}
    )


def test_normalized_document_and_question_use_the_same_rules() -> None:
    collection = make_collection(["Revenue? FERN-3", "cost", "profit"])
    result = asyncio.run(
        ChromaBm25Index(collection, "normalized").keyword_search(_scope(), "revenue fern", 3)
    )
    assert [item["document_id"] for item in result] == ["0"]


@pytest.mark.parametrize("question", ["???", "_", " "])
def test_wordless_question_returns_no_keyword_results(question) -> None:
    assert (
        asyncio.run(
            ChromaBm25Index(
                make_collection(["revenue", "cost", "profit"]), "normalized"
            ).keyword_search(_scope(), question, 3)
        )
        == []
    )


@pytest.mark.parametrize(
    "mode, documents", [("normalized", ["???", "_", ""]), ("whitespace", ["", " ", "\t"])]
)
def test_wordless_corpus_does_not_crash_bm25(mode, documents) -> None:
    index = ChromaBm25Index(make_collection(documents), mode)
    assert asyncio.run(index.keyword_search(_scope(), "word", 3)) == []


def test_wordless_question_keeps_dense_candidates_in_combined_search() -> None:
    from unittest.mock import AsyncMock

    collection = make_collection(["revenue", "cost", "profit"])
    index = ChromaBm25Index(collection, "normalized")
    dense = [
        {
            "document_id": "0",
            "version_id": "0",
            "source_url": None,
            "document": "test.pdf",
            "text": "revenue",
            "page": 1,
            "chunk_id": 0,
            "score": 0.8,
        }
    ]
    index.dense_search = AsyncMock(return_value=dense)
    result = asyncio.run(
        search(
            "???",
            3,
            _scope(),
            RetrievalConfig(tokenizer="normalized", rerank=False),
            index,
            [0.1],
        )
    )
    assert [
        {key: value for key, value in item.items() if key != "rrf_score"} for item in result.items
    ] == dense


def test_unknown_keyword_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer"):
        keyword_tokens("revenue", "unknown")
    with pytest.raises(ValueError, match="Unsupported tokenizer"):
        RetrievalConfig(tokenizer="unknown")
