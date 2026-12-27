import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from margin.services import extraction
from margin.services.chunking import chunk_text
from margin.services.generation import _evidence_snippet, _prepare_grounded_request
from margin.services.vector_store import get_chroma_path

ROOT = Path(__file__).resolve().parents[1]


def test_oversized_paragraphs_respect_chunk_size() -> None:
    chunks = chunk_text("x" * 9_500, 7, "chars-4000")

    assert len(chunks) == 3
    assert all(len(chunk["text"]) <= 4_000 for chunk in chunks)
    assert all(chunk["page"] == 7 for chunk in chunks)


def test_evidence_snippet_selects_relevant_later_passage() -> None:
    text = (
        "General introductory material with no useful figures. "
        "The quarterly mobility revenue reached $1,092 million after demand improved. "
        "Closing boilerplate."
    )

    snippet = _evidence_snippet(text, "What was the quarterly mobility revenue?")

    assert "$1,092 million" in snippet
    assert "General introductory" not in snippet


def test_shared_generation_preparation_uses_evidence_snippet() -> None:
    prompt, citations = _prepare_grounded_request(
        "What was mobility revenue?",
        [
            {
                "document": "report.pdf",
                "document_id": "document-1",
                "page": 2,
                "chunk_id": 4,
                "score": 0.9,
                "text": "Introduction. Mobility revenue was $1,092 million.",
            }
        ],
    )

    assert "[1] (File: report.pdf, Page: 2)" in prompt
    assert "[Source 1]" not in prompt
    assert citations[0].source_id == 1
    assert citations[0].snippet == "Mobility revenue was $1,092 million."
    assert citations[0].page == 2


def test_uv_build_uses_the_real_flat_package() -> None:
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert configuration["tool"]["uv"]["build-backend"] == {
        "module-name": "margin",
        "module-root": "",
    }
    assert not list((ROOT / "src" / "margin").glob("*.py"))


def test_nginx_leaves_multipart_headroom() -> None:
    nginx_configuration = (ROOT / "frontend" / "nginx.conf").read_text()

    assert "client_max_body_size 26M;" in nginx_configuration


def test_nginx_serves_pdf_worker_modules_as_javascript() -> None:
    nginx_configuration = (ROOT / "frontend" / "nginx.conf").read_text()

    assert "location ~ \\.mjs$" in nginx_configuration
    assert "default_type application/javascript;" in nginx_configuration


def test_chroma_path_uses_runtime_data_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MARGIN_DATA_DIR", str(tmp_path))

    assert get_chroma_path() == tmp_path / "chroma"


def test_layout_extraction_keeps_original_page_numbers(monkeypatch) -> None:
    document = SimpleNamespace(close=Mock())
    monkeypatch.setattr(extraction, "_open_pdf", lambda **kwargs: document)
    monkeypatch.setattr(
        extraction.pymupdf4llm,
        "to_markdown",
        lambda *args, **kwargs: [
            {"text": " "},
            {"text": " Evidence on page two "},
        ],
    )
    assert extraction.extract_pages(b"%PDF-test") == [
        {"text": "Evidence on page two", "page": 2},
    ]
    document.close.assert_called_once()


def test_plain_text_fallback_keeps_original_page_numbers(monkeypatch) -> None:
    close = Mock()

    class Document(list):
        def close(self):
            close()

    document = Document(
        [
            SimpleNamespace(get_text=lambda option: " "),
            SimpleNamespace(get_text=lambda option: " Plain evidence "),
        ]
    )
    monkeypatch.setattr(extraction, "_open_pdf", lambda **kwargs: document)
    monkeypatch.setattr(extraction.pymupdf4llm, "to_markdown", Mock(side_effect=ValueError()))
    assert extraction.extract_pages(b"%PDF-test") == [{"text": "Plain evidence", "page": 2}]
    close.assert_called_once()
