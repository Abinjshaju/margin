"""Unit tests for filename sanitization and format detection."""

from __future__ import annotations

import pytest

from margin.errors import InvalidRequest, UnsupportedType
from margin.reading.formats import clean_filename, detect_format


def test_clean_filename_strips_paths_and_rejects_control_chars() -> None:
    assert clean_filename("../../secret/report.pdf") == "report.pdf"
    assert clean_filename("C:\\Users\\someone\\notes.txt") == "notes.txt"
    with pytest.raises(InvalidRequest):
        clean_filename("a" * 256 + ".pdf")
    with pytest.raises(InvalidRequest):
        clean_filename("bad\nname.pdf")
    with pytest.raises(InvalidRequest):
        clean_filename("a\ud800.pdf")


def test_detect_format_checks_extension_and_bytes() -> None:
    assert detect_format("doc.pdf", b"%PDF-1.7\n...") == "application/pdf"
    assert detect_format("notes.txt", b"hello world") == "text/plain"
    assert detect_format("readme.md", b"# Title\n") == "text/markdown"
    assert detect_format("guide.MARKDOWN", b"text") == "text/markdown"

    with pytest.raises(UnsupportedType):
        detect_format("fake.pdf", b"not a pdf")
    with pytest.raises(UnsupportedType):
        detect_format("bin.txt", b"abc\x00def")
    with pytest.raises(UnsupportedType):
        detect_format("bin.md", b"\x00")
    with pytest.raises(UnsupportedType):
        detect_format("image.png", b"\x89PNG")
