"""Filename sanitization and format detection from extension + magic/head bytes."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from margin.errors import InvalidRequest, UnsupportedType

MediaType = Literal["application/pdf", "text/plain", "text/markdown"]

MAX_FILENAME_CHARS = 255
HEAD_BYTES = 1024


def clean_filename(filename: str) -> str:
    """Keep only the last path component and reject control characters or oversized names."""
    name = Path(filename.replace("\\", "/")).name
    if not name or name in {".", ".."}:
        raise InvalidRequest("Filename is required")
    if len(name) > MAX_FILENAME_CHARS:
        raise InvalidRequest(f"Filename exceeds {MAX_FILENAME_CHARS} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise InvalidRequest("Filename contains invalid control characters")
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequest("Filename is not valid UTF-8") from exc
    return name


def detect_format(filename: str, head: bytes) -> MediaType:
    """Verify extension and leading bytes together, returning the canonical media type."""
    name = clean_filename(filename)
    suffix = Path(name).suffix.lower()
    sample = head[:HEAD_BYTES]

    if suffix == ".pdf":
        if b"%PDF-" not in sample:
            raise UnsupportedType("File content is not a valid PDF")
        return "application/pdf"
    if suffix == ".txt":
        if b"\x00" in sample:
            raise UnsupportedType("Binary file is not valid plain text")
        return "text/plain"
    if suffix in {".md", ".markdown"}:
        if b"\x00" in sample:
            raise UnsupportedType("Binary file is not valid Markdown")
        return "text/markdown"
    raise UnsupportedType(f"Unsupported file extension: {suffix or 'none'}")
