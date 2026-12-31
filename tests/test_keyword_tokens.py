import pytest

from margin.services.search import RetrievalConfig
from margin.services.search.keywords import keyword_tokens


@pytest.mark.parametrize("text", ["Revenue? FERN-3", " Café\n中文  API_v2\t", "??? _", ""])
def test_words_are_split_at_whitespace_in_lower_case(text) -> None:
    assert keyword_tokens(text) == text.lower().split()


@pytest.mark.parametrize("tokenizer", ["unknown", "normalized"])
def test_other_ways_of_splitting_words_are_refused(tokenizer) -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer"):
        RetrievalConfig(tokenizer=tokenizer)
