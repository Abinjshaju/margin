"""Read plain text and Markdown files into a single 1-indexed page."""

from __future__ import annotations

from margin.reading.pdf import PdfLimits, UnreadableDocument
from margin.services.records import Page


def read_text(contents: bytes, limits: PdfLimits) -> list[Page]:
    """Decode UTF-8 text (stripping optional BOM), rejecting NUL bytes and oversized files."""
    if b"\x00" in contents:
        raise UnreadableDocument("The file contains invalid null bytes.")
    try:
        decoded = contents.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnreadableDocument("The file is not valid UTF-8 text.") from exc

    decoded = decoded.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if len(decoded) > limits.max_characters:
        raise UnreadableDocument(
            f"The file contains more than {limits.max_characters} characters of text."
        )
    cleaned = decoded.strip()
    if not cleaned:
        return []
    return [{"page": 1, "text": cleaned}]
