import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from margin.main import _cors_origins
from margin.models.schemas import ChatRequest
from margin.services.ingestion import _validated_pdf_filename


def test_chat_question_has_a_hard_length_limit() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(question="x" * 4001)


def test_default_cors_origins_are_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARGIN_CORS_ORIGINS", raising=False)

    assert _cors_origins() == ["http://localhost:3000", "http://localhost:5173"]


def test_pdf_extension_without_pdf_signature_is_rejected() -> None:
    with pytest.raises(HTTPException, match="valid PDF") as error:
        _validated_pdf_filename("untrusted.pdf", b"not actually a pdf")

    assert error.value.status_code == 400
