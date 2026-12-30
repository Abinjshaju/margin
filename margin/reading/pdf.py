"""Read PDFs into page-preserving text with safe failure reasons."""

from __future__ import annotations

import logging
import re
import statistics
import unicodedata
from dataclasses import dataclass
from typing import Any

import pypdfium2 as pdfium

from margin.services.records import Page

logger = logging.getLogger(__name__)

_DAMAGED_REASON = "The PDF is damaged or not a valid PDF."
_ENCRYPTED_REASON = "The PDF is encrypted and cannot be read."

# PDFium marks a soft hyphenation break with U+FFFE and removes the line break.
# Removing the mark restores the split word.
_PDFIUM_HYPHEN_BREAK = "\ufffe"
_PLAIN_HYPHEN_BREAK = re.compile(
    r"([^\W\d_])-\n[ \t]*([^\W\d_])",
)
_LIGATURE_TABLE = str.maketrans(
    {chr(code): unicodedata.normalize("NFKC", chr(code)) for code in range(0xFB00, 0xFB07)}
)
_CONTROL_CATEGORIES = {"Cc", "Cf"}
_COLUMN_ALIGNMENT_TOLERANCE = 8.0
_MIN_CELL_GAP_RATIO = 1.5
_MIN_CELL_GAP = 6.0


@dataclass(frozen=True)
class PdfLimits:
    """Bounds applied while reading one PDF."""

    max_pages: int = 2000
    max_characters: int = 20_000_000


class UnreadableDocument(ValueError):
    """A PDF that could not be read; reason is safe to show to a user."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _Cell:
    text: str
    left: float
    right: float


@dataclass(frozen=True)
class _Line:
    text: str
    cells: tuple[_Cell, ...] = ()


Box = tuple[float, float, float, float]
LineChar = tuple[str, Box | None]


def _replace_plain_hyphen_break(match: re.Match[str]) -> str:
    following = match.group(2)
    if not following.islower():
        return match.group(0)
    return match.group(1) + following


def _normalize_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_LIGATURE_TABLE)
    text = "".join(
        " " if character == "\t" else character
        for character in text
        if character == "\n"
        or character == "\t"
        or unicodedata.category(character) not in _CONTROL_CATEGORIES
    )
    text = text.replace(_PDFIUM_HYPHEN_BREAK + "\n", "").replace(_PDFIUM_HYPHEN_BREAK, "")
    # PDFium converts most trailing hyphens to U+FFFE. Some PDFs still produce a
    # plain hyphen at a line break; join it only before a lowercase continuation.
    # A genuine compound broken at its hyphen (for example "well-\nknown") loses
    # its hyphen; a hyphen inside a line is untouched.
    text = _PLAIN_HYPHEN_BREAK.sub(_replace_plain_hyphen_break, text)
    return text.strip()


def _analyze_line(chars: list[LineChar]) -> _Line:
    text = "".join(character for character, _box in chars)
    visible = [
        (position, character, box)
        for position, (character, box) in enumerate(chars)
        if box is not None and not character.isspace()
    ]
    if len(visible) < 2:
        return _Line(text)

    heights = [box[3] - box[1] for _position, _character, box in visible if box[3] > box[1]]
    if not heights:
        return _Line(text)
    gap_threshold = max(_MIN_CELL_GAP, statistics.median(heights) * _MIN_CELL_GAP_RATIO)

    cells: list[_Cell] = []
    cell_start = 0
    first_box = visible[0][2]
    cell_left = first_box[0]
    cell_right = first_box[2]
    previous_box = first_box
    for position, _character, box in visible[1:]:
        if box[0] - previous_box[2] > gap_threshold:
            cell_text = text[cell_start:position].strip()
            if cell_text:
                cells.append(_Cell(cell_text, cell_left, cell_right))
            cell_start = position
            cell_left = box[0]
        cell_right = box[2]
        previous_box = box
    final_text = text[cell_start:].strip()
    if final_text:
        cells.append(_Cell(final_text, cell_left, cell_right))
    return _Line(text, tuple(cells) if len(cells) >= 2 else ())


def _text_lines(text_page: Any, raw_text: str) -> list[_Line]:
    if len(raw_text) != text_page.count_chars():
        return [
            _Line(line) for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        ]

    lines: list[_Line] = []
    current: list[LineChar] = []
    previous_cr = False
    try:
        for index, character in enumerate(raw_text):
            if character == "\r":
                lines.append(_analyze_line(current))
                current = []
                previous_cr = True
                continue
            if character == "\n":
                if previous_cr:
                    previous_cr = False
                    continue
                lines.append(_analyze_line(current))
                current = []
                continue
            previous_cr = False
            if character.isspace():
                current.append((character, None))
            else:
                current.append((character, text_page.get_charbox(index)))
    except pdfium.PdfiumError:
        logger.warning("PDF character layout was unavailable; keeping plain page text")
        return [
            _Line(line) for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        ]
    if current:
        lines.append(_analyze_line(current))
    return lines


def _line_has_same_columns(reference: _Line, candidate: _Line) -> bool:
    if len(reference.cells) < 2 or len(candidate.cells) != len(reference.cells):
        return False
    for left_cell, right_cell in zip(reference.cells, candidate.cells, strict=True):
        left_center = (left_cell.left + left_cell.right) / 2
        right_center = (right_cell.left + right_cell.right) / 2
        if not (
            abs(left_cell.left - right_cell.left) <= _COLUMN_ALIGNMENT_TOLERANCE
            or abs(left_cell.right - right_cell.right) <= _COLUMN_ALIGNMENT_TOLERANCE
            or abs(left_center - right_center) <= _COLUMN_ALIGNMENT_TOLERANCE
        ):
            return False
    return True


def _table_lines_at(lines: list[_Line], start: int) -> tuple[list[_Line], int] | None:
    first = lines[start]
    if len(first.cells) < 2:
        return None
    block = [first]
    index = start + 1
    while index < len(lines) and _line_has_same_columns(first, lines[index]):
        block.append(lines[index])
        index += 1
    if len(block) < 2:
        return None
    return block, index


def _markdown_table_lines(lines: list[_Line]) -> list[str]:
    rows = [[cell.text.replace("|", "\\|") for cell in line.cells] for line in lines]
    header = rows[0]
    rendered = ["| " + " | ".join(header) + " |"]
    rendered.append("| " + " | ".join("---" for _ in header) + " |")
    rendered.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return rendered


def _render_lines(lines: list[_Line]) -> str:
    output: list[str] = []
    index = 0
    while index < len(lines):
        table = _table_lines_at(lines, index)
        if table is not None:
            block, next_index = table
            output.extend(_markdown_table_lines(block))
            index = next_index
            continue
        if lines[index].text.strip():
            output.append(lines[index].text)
        index += 1
    return "\n".join(output)


def _extract_page_text(text_page: Any, raw_text: str) -> str:
    lines = _text_lines(text_page, raw_text)
    return _normalize_page_text(_render_lines(lines))


def _read_pages(document: Any, limits: PdfLimits) -> list[Page]:
    page_count = len(document)
    if page_count > limits.max_pages:
        raise UnreadableDocument(f"The PDF has more than {limits.max_pages} pages.")

    pages: list[Page] = []
    character_count = 0
    for index in range(page_count):
        page = document[index]
        text = ""
        try:
            text_page = page.get_textpage()
            try:
                raw_text = text_page.get_text_range()
                if raw_text:
                    text = _extract_page_text(text_page, raw_text)
            finally:
                text_page.close()
        finally:
            page.close()
        if not text:
            continue
        character_count += len(text)
        if character_count > limits.max_characters:
            raise UnreadableDocument(
                f"The PDF contains more than {limits.max_characters} characters of text."
            )
        pages.append({"page": index + 1, "text": text})
    return pages


def read_pdf(contents: bytes, limits: PdfLimits) -> list[Page]:
    """Extract 1-indexed pages, omitting pages without text."""
    try:
        document = pdfium.PdfDocument(contents)
    except pdfium.PdfiumError as exc:
        logger.warning("PDF could not be opened: %s", type(exc).__name__)
        if exc.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
            raise UnreadableDocument(_ENCRYPTED_REASON) from exc
        raise UnreadableDocument(_DAMAGED_REASON) from exc
    except Exception as exc:  # noqa: BLE001 - unexpected loader errors must stay safe and internal
        logger.warning("PDF loader failed: %s", type(exc).__name__, exc_info=True)
        raise UnreadableDocument(_DAMAGED_REASON) from exc

    try:
        if pdfium.raw.FPDF_GetSecurityHandlerRevision(document.raw) != -1:
            raise UnreadableDocument(_ENCRYPTED_REASON)
        return _read_pages(document, limits)
    except UnreadableDocument:
        raise
    except pdfium.PdfiumError as exc:
        logger.warning("PDF text extraction failed: %s", type(exc).__name__, exc_info=True)
        raise UnreadableDocument(_DAMAGED_REASON) from exc
    except Exception as exc:  # noqa: BLE001 - safe boundary around library extraction failures
        logger.warning("Unexpected PDF extraction failure: %s", type(exc).__name__, exc_info=True)
        raise UnreadableDocument(_DAMAGED_REASON) from exc
    finally:
        document.close()
