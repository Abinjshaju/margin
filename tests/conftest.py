from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from margin.services import providers, tokens
from margin.services.query_vectors import remembered


@pytest.fixture(autouse=True)
def reset_caches() -> Iterator[None]:
    tokens.load_tokenizer.cache_clear()
    tokens._optional_tokenizer.cache_clear()
    # One test's outage must not close the door on the next one's model.
    providers.get_breaker.cache_clear()
    remembered.resize(0)
    yield
    tokens.load_tokenizer.cache_clear()
    tokens._optional_tokenizer.cache_clear()


@pytest.fixture
def tokenizer(monkeypatch: pytest.MonkeyPatch) -> Iterator[Tokenizer]:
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
    tokens._optional_tokenizer.cache_clear()
    monkeypatch.setattr(tokens, "get_flashrank_ranker", lambda: SimpleNamespace(tokenizer=original))
    yield original
    tokens.load_tokenizer.cache_clear()
    tokens._optional_tokenizer.cache_clear()
