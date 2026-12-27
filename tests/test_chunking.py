import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from margin.services import tokens
from margin.services.chunking import chunk_text
from margin.services.search import RetrievalConfig, pipeline, reranking, search


@pytest.fixture
def tokenizer(monkeypatch):
    vocabulary = [
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "word",
        "q",
        "p",
        "a",
        "##a",
        "b",
        "##b",
        "café",
        "中",
        "文",
        "🙂",
        "|",
        "-",
        ":",
        "head",
        "value",
        "tail",
    ]
    original = Tokenizer(
        models.WordPiece(
            {text: i for i, text in enumerate(vocabulary)},
            unk_token="[UNK]",
            max_input_chars_per_word=20000,
        )
    )
    original.normalizer = normalizers.BertNormalizer(lowercase=False, strip_accents=False)
    original.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    original.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    original.enable_truncation(max_length=512)
    original.enable_padding(length=512)
    tokens.load_tokenizer.cache_clear()
    monkeypatch.setattr(tokens, "get_flashrank_ranker", lambda: SimpleNamespace(tokenizer=original))
    yield original
    tokens.load_tokenizer.cache_clear()
    tokens._optional_tokenizer.cache_clear()


def reconstruct(parts: list[str]) -> str:
    combined = parts[0]
    for part in parts[1:]:
        overlap = max(
            (
                size
                for size in range(min(len(combined), len(part)) + 1)
                if combined.endswith(part[:size])
            ),
            default=0,
        )
        combined += part[overlap:]
    return combined


def test_chars_mode_retains_existing_outputs_without_loading_a_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(
        tokens, "load_tokenizer", Mock(side_effect=AssertionError("baseline must not load"))
    )
    text = "x" * 9500
    chunks = chunk_text(text, 7, "chars-4000")
    assert chunks == [
        {"text": text[start:end], "page": 7}
        for start, end in ((0, 4000), (3700, 7700), (7400, 11400))
    ]
    assert chunk_text("one\n\ntwo", 3, "chars-4000") == [{"text": "one\n\ntwo", "page": 3}]


@pytest.mark.parametrize("mode", ["tokens-256", "tokens-384"])
def test_token_chunks_fit_and_unicode_text_is_not_lost(tokenizer, mode) -> None:
    text = " ".join(f"word café 中文 🙂 {i} {'a' * (i % 7 + 1)} tail" for i in range(400))
    chunks = chunk_text(text, 9, mode)
    limit = int(mode.split("-")[1])
    assert len(chunks) > 1
    assert all(
        tokens.count_tokens(chunk["text"]) <= limit and chunk["page"] == 9 for chunk in chunks
    )
    assert reconstruct([chunk["text"] for chunk in chunks]) == text
    assert tokenizer.truncation["max_length"] == tokenizer.padding["length"] == 512


@pytest.mark.parametrize("mode", ["chars-4000", "tokens-256", "tokens-384"])
def test_whitespace_pages_produce_no_chunks(mode) -> None:
    assert chunk_text(" \n\t  ", 4, mode) == []


def test_paragraphs_remain_whole_and_small_previous_paragraph_overlaps(tokenizer) -> None:
    first = "word " * 200
    small = "q " * 20
    last = "p " * 100
    chunks = chunk_text(f"{first.strip()}\n\n{small.strip()}\n\n{last.strip()}", 1, "tokens-256")
    assert chunks[0]["text"] == first.strip() + "\n\n" + small.strip()
    assert chunks[1]["text"] == small.strip() + "\n\n" + last.strip()


def test_long_table_splits_between_rows_and_repeats_header(tokenizer) -> None:
    header = "| head | value |\n|---|---|"
    rows = [f"| {i} | word word word word |" for i in range(100)]
    chunks = chunk_text(header + "\n" + "\n".join(rows), 5, "tokens-256")
    assert len(chunks) > 1
    assert all(chunk["text"].startswith(header + "\n") for chunk in chunks)
    assert all(tokens.count_tokens(chunk["text"]) <= 256 for chunk in chunks)
    assert [line for chunk in chunks for line in chunk["text"].splitlines()[2:]] == rows


def test_oversized_table_row_is_split_as_exact_slices_with_header(tokenizer) -> None:
    header = "| head | value |\n|---|---|"
    row = "| " + " ".join(str(i) + "a" * (i % 11 + 1) for i in range(500)) + " |"
    chunks = chunk_text(header + "\n" + row, 2, "tokens-384")
    assert len(chunks) > 1
    assert all(chunk["text"].startswith(header + "\n") for chunk in chunks)
    assert all(tokens.count_tokens(chunk["text"]) <= 384 for chunk in chunks)
    assert reconstruct([chunk["text"][len(header) + 1 :] for chunk in chunks]) == row


def test_expensive_table_header_is_treated_as_plain_text(tokenizer) -> None:
    header = "| " + "word " * 150 + "| value |\n|---|---|"
    text = header + "\n" + "\n".join(f"| {i} | word |" for i in range(100))
    chunks = chunk_text(text, 1, "tokens-256")
    assert len(chunks) > 1
    assert not all(chunk["text"].startswith(header) for chunk in chunks)
    assert reconstruct([chunk["text"] for chunk in chunks]) == text


def test_missing_tokenizer_uses_conservative_cap_and_warns_once(monkeypatch, caplog) -> None:
    unavailable = Mock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(tokens, "load_tokenizer", unavailable)
    with caplog.at_level(logging.WARNING):
        chunks = chunk_text("x" * 9500, 6, "tokens-256")
        assert tokens.count_tokens("abc") == 2
        assert tokens.shorten("abcdef", 2) == "abcd"
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is not None
    assert all(len(chunk["text"]) <= 512 and chunk["page"] == 6 for chunk in chunks)
    assert all(chunk["text"] == "x" * len(chunk["text"]) for chunk in chunks)
    assert sum(len(chunk["text"]) for chunk in chunks) >= 9500
    unavailable.assert_called_once()


def test_shortening_is_an_exact_bounded_prefix_without_special_tokens(tokenizer) -> None:
    text = "word café 中文 🙂 " * 100
    shortened = tokens.shorten(text, 125)
    assert text.startswith(shortened) and tokens.count_tokens(shortened) <= 125
    assert tokens.count_tokens("word") == 1
    assert tokens.shorten("word", 0) == ""


@pytest.mark.parametrize(
    "mode, limit, budget", [("tokens-256", 256, 253), ("tokens-384", 384, 125)]
)
def test_reranking_shortens_only_question_and_preserves_the_entire_chunk(
    tokenizer, monkeypatch, mode, limit, budget
) -> None:
    question, text = "q " * 400, "p " * limit
    candidates = [
        {
            "document_id": str(i),
            "document": "doc",
            "page": 1,
            "chunk_id": i,
            "text": text,
            "score": 0.8,
        }
        for i in range(2)
    ]
    ranker = Mock()

    def rerank(request):
        assert tokens.count_tokens(request.query) <= budget
        assert request.passages[0]["text"] == text
        paired = tokenizer.encode(request.query, text)
        assert len(paired.ids) == 512
        assert paired.sequence_ids.count(1) == limit
        return [{**row, "score": 0.9} for row in request.passages]

    ranker.rerank.side_effect = rerank
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: ranker)
    embed = AsyncMock(return_value=[[0.1]])
    monkeypatch.setattr(pipeline, "embed_texts", embed)
    index = SimpleNamespace(
        count=lambda: 2,
        dense_search=Mock(return_value=candidates),
        keyword_search=Mock(return_value=[]),
    )
    result = asyncio.run(search(question, 2, None, RetrievalConfig(chunking=mode), index))
    assert result.reranked is True
    embed.assert_awaited_once_with([question], kind="query")
    index.keyword_search.assert_called_once_with(question, 2, None)


def test_baseline_reranker_receives_full_question(tokenizer, monkeypatch) -> None:
    ranker = Mock()
    ranker.rerank.side_effect = lambda request: [{**row, "score": 0.9} for row in request.passages]
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: ranker)
    candidates = [
        {
            "document_id": str(i),
            "document": "doc",
            "page": 1,
            "chunk_id": i,
            "text": "word",
            "score": 0.8,
        }
        for i in range(2)
    ]
    question = "q " * 600
    reranking.rerank_candidates(question, candidates, 2, True)
    assert ranker.rerank.call_args.args[0].query == question


@pytest.mark.parametrize("mode", ["tokens-256", "tokens-384"])
def test_long_text_slices_preserve_all_9500_characters(tokenizer, mode) -> None:
    text = " ".join(f"{i} word" for i in range(2000))[:9499] + "x"
    chunks = chunk_text(text, 8, mode)
    limit = RetrievalConfig(chunking=mode).token_limit
    assert limit is not None and len(text) == 9500
    assert all(tokens.count_tokens(chunk["text"]) <= limit for chunk in chunks)
    assert reconstruct([chunk["text"] for chunk in chunks]) == text
    assert all(chunk["page"] == 8 for chunk in chunks)


def test_long_word_is_cut_into_bounded_exact_slices(tokenizer) -> None:
    chunks = chunk_text("a" * 700, 1, "tokens-256")
    assert all(tokens.count_tokens(chunk["text"]) <= 256 for chunk in chunks)
    assert sum(len(chunk["text"]) for chunk in chunks) - (len(chunks) - 1) * 32 == 700


def test_long_unicode_paragraph_retains_original_line_endings(tokenizer) -> None:
    text = "".join(f"{i} café 中文 🙂 word\r\n" for i in range(400)) + "tail"
    chunks = chunk_text(text, 1, "tokens-256")
    assert reconstruct([chunk["text"] for chunk in chunks]) == text
    assert all(tokens.count_tokens(chunk["text"]) <= 256 for chunk in chunks)


@pytest.mark.parametrize("mode", ["tokens-256", "tokens-384"])
@pytest.mark.parametrize("table", [False, True], ids=["paragraph", "table-row"])
def test_wordpiece_unknown_long_word_is_bounded_without_losing_text(tokenizer, mode, table) -> None:
    tokenizer.model.max_input_chars_per_word = 100
    header = "| head | value |\n|---|---|\n" if table else ""
    text = "| " + "x" * 9500 + " |" if table else "x" * 9500
    strict = tokens.load_tokenizer()
    assert len(strict.encode("x" * 9500, add_special_tokens=False).ids) == 1
    chunks = chunk_text(header + text, 1, mode)
    limit = RetrievalConfig(chunking=mode).token_limit
    assert limit is not None and len(chunks) > 1
    assert all(chunk["text"].startswith(header) for chunk in chunks)
    assert all(
        chunk["page"] == 1 and tokens.count_tokens(chunk["text"]) <= limit for chunk in chunks
    )
    assert all(
        len(strict.encode(chunk["text"], add_special_tokens=False).ids) <= limit for chunk in chunks
    )
    bodies = [chunk["text"][len(header) :] for chunk in chunks]
    assert all(len(body) <= limit * 2 for body in bodies)
    combined = bodies[0]
    for body in bodies[1:]:
        overlap = max(
            size
            for size in range(min(limit // 8 * 2, len(body)) + 1)
            if combined.endswith(body[:size])
        )
        combined += body[overlap:]
    assert combined == text
