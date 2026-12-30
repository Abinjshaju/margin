import pytest
from pydantic import ValidationError

from margin.api.schemas import SearchRequest
from margin.errors import UnsupportedType
from margin.reading.formats import detect_format
from margin.settings import Settings


def test_question_has_a_hard_length_limit() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(question="x" * 4001)


def test_search_and_answers_default_to_eight_passages() -> None:
    assert SearchRequest(question="q").limit == 8


def test_default_cors_origins_are_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARGIN_CORS_ORIGINS", raising=False)

    origins = Settings.from_env().cors_origins

    assert origins == ("http://localhost:3000", "http://localhost:5173")


def test_pdf_extension_without_pdf_signature_is_rejected() -> None:
    with pytest.raises(UnsupportedType, match="valid PDF"):
        detect_format("untrusted.pdf", b"not actually a pdf")
