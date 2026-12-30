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

# PDFium marks a hyphen at a line end with U+FFFE and may remove the line break.
_PDFIUM_HYPHEN_BREAK = "\ufffe"
_PDFIUM_BREAK = re.compile(_PDFIUM_HYPHEN_BREAK + r"\n?[ \t]*")
# Some PDFs still produce a plain hyphen at a line break.
_PLAIN_HYPHEN_BREAK = re.compile(r"(?<=[^\W_])-\n[ \t]*(?=[^\s-])")
_LIGATURE_TABLE = str.maketrans(
    {chr(code): unicodedata.normalize("NFKC", chr(code)) for code in range(0xFB00, 0xFB07)}
)
_CONTROL_CATEGORIES = {"Cc", "Cf"}
# Zero-width non-joiner and joiner change how Persian and Indic words are spelt.
_KEPT_CONTROLS = {"\u200c", "\u200d"}
# A first column made only of these is a list with a hanging indent.
_LIST_MARKER = re.compile(r"\(?(\d{1,3}|[A-Za-z]|[ivxIVX]{1,4})[.)]|[-•◦▪‣–—*·]")
_COLUMN_ALIGNMENT_TOLERANCE = 2.0
_MIN_TABLE_ROWS = 3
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
    left: float = 0.0
    right: float = 0.0


Box = tuple[float, float, float, float]
LineChar = tuple[str, Box | None]


def _join_at_hyphen(match: re.Match[str]) -> str:
    """Drop the line break, and the hyphen too when it only split a word.

    A compound broken at its own hyphen before a lowercase letter (for example
    "well-" / "known") cannot be told apart from a split word and loses it.
    """
    text = match.string
    splits_word = (
        text[match.start() - 1 : match.start()].isalpha()
        and text[match.end() : match.end() + 1].islower()
    )
    return "" if splits_word else "-"


def _is_kept(character: str) -> bool:
    if character in "\n\t" or character in _KEPT_CONTROLS:
        return True
    return unicodedata.category(character) not in _CONTROL_CATEGORIES


def _normalize_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_LIGATURE_TABLE)
    text = _PDFIUM_BREAK.sub(_join_at_hyphen, text)
    text = text.replace("\u00ad\n", "").replace("\u00ad", "")
    text = "".join(" " if char == "\t" else char for char in text if _is_kept(char))
    text = _PLAIN_HYPHEN_BREAK.sub(_join_at_hyphen, text)
    return text.strip()


def _analyze_line(chars: list[LineChar]) -> _Line:
    text = "".join(character for character, _box in chars)
    visible = [
        (position, character, box)
        for position, (character, box) in enumerate(chars)
        if box is not None and not character.isspace()
    ]
    if not visible:
        return _Line(text)
    left, right = visible[0][2][0], visible[-1][2][2]

    heights = [box[3] - box[1] for _position, _character, box in visible if box[3] > box[1]]
    if len(visible) < 2 or not heights:
        return _Line(text, left=left, right=right)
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
    return _Line(text, tuple(cells) if len(cells) >= 2 else (), left, right)


def _unplaced_lines(raw_text: str) -> list[_Line]:
    """Lines without positions, so that none of them can form a table."""
    return [_Line(line) for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


def _text_lines(text_page: Any, raw_text: str) -> list[_Line]:
    if len(raw_text) != text_page.count_chars():
        logger.warning("PDF character layout does not match its text; keeping plain page text")
        return _unplaced_lines(raw_text)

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
        return _unplaced_lines(raw_text)
    if current:
        lines.append(_analyze_line(current))
    return lines


Span = tuple[float, float]


def _edges(cell: _Cell) -> tuple[float, float, float]:
    return cell.left, cell.right, (cell.left + cell.right) / 2.0


class _Columns:
    """Running edge ranges of each column, so that each row is checked only once."""

    def __init__(self, first: _Line) -> None:
        self._spans: list[list[Span]] = [
            [(edge, edge) for edge in _edges(cell)] for cell in first.cells
        ]

    def _widened(self, row: _Line) -> list[list[Span]] | None:
        """The ranges with this row included, or None when it does not line up."""
        if len(row.cells) != len(self._spans):
            return None
        widened = [
            [
                (min(low, edge), max(high, edge))
                for (low, high), edge in zip(column, _edges(cell), strict=True)
            ]
            for column, cell in zip(self._spans, row.cells, strict=True)
        ]
        for column in widened:
            if all(high - low > _COLUMN_ALIGNMENT_TOLERANCE for low, high in column):
                return None
        return widened

    def fits(self, row: _Line) -> bool:
        return self._widened(row) is not None

    def add(self, row: _Line) -> bool:
        widened = self._widened(row)
        if widened is None:
            return False
        self._spans = widened
        return True

    def cell_continued_by(self, line: _Line) -> int | None:
        """The column whose left edge the line starts at and whose width holds it."""
        for index, ((low, high), *_) in enumerate(self._spans):
            if low - _COLUMN_ALIGNMENT_TOLERANCE <= line.left <= high + _COLUMN_ALIGNMENT_TOLERANCE:
                following = self._spans[index + 1 : index + 2]
                return index if not following or line.right <= following[0][0][0] else None
        return None


def _wrapped_column(columns: _Columns, lines: list[_Line], index: int) -> int | None:
    """The column continued by a wrapped line, which must have another row below it."""
    line = lines[index]
    if line.cells or line.right <= line.left or index + 1 >= len(lines):
        return None
    return columns.cell_continued_by(line) if columns.fits(lines[index + 1]) else None


def _aligned_block(lines: list[_Line], start: int) -> tuple[list[list[str]], int]:
    """The cell texts of the aligned rows at start, and the index of the line after them."""
    columns = _Columns(lines[start])
    rows = [[cell.text for cell in lines[start].cells]]
    index = start + 1
    while index < len(lines):
        if columns.add(lines[index]):
            rows.append([cell.text for cell in lines[index].cells])
        elif (column := _wrapped_column(columns, lines, index)) is not None:
            rows[-1][column] += " " + lines[index].text.strip()
        else:
            break
        index += 1
    return rows, index


def _is_list(rows: list[list[str]]) -> bool:
    return all(_LIST_MARKER.fullmatch(row[0]) for row in rows)


def _markdown_table_lines(rows: list[list[str]]) -> list[str]:
    escaped = [[cell.replace("|", "\\|") for cell in row] for row in rows]
    separator = ["---"] * len(escaped[0])
    return ["| " + " | ".join(row) + " |" for row in (escaped[0], separator, *escaped[1:])]


def _plain_lines(lines: list[_Line]) -> list[str]:
    collapsed = (re.sub(r"[ \t]+", " ", line.text).strip() for line in lines)
    return [text for text in collapsed if text]


def _render_lines(lines: list[_Line]) -> str:
    output: list[str] = []
    index = 0
    while index < len(lines):
        end = index + 1
        if lines[index].cells:
            rows, block_end = _aligned_block(lines, index)
            # A whole list is emitted at once; retrying each of its lines is quadratic.
            if _is_list(rows):
                output.extend(_plain_lines(lines[index:block_end]))
                index = block_end
                continue
            if len(rows) >= _MIN_TABLE_ROWS:
                output.extend(_markdown_table_lines(rows))
                index = block_end
                continue
        output.extend(_plain_lines(lines[index:end]))
        index = end
    return "\n".join(output)


def _extract_page_text(text_page: Any, raw_text: str) -> str:
    lines = _text_lines(text_page, raw_text)
    return _normalize_page_text(_render_lines(lines))


def _require_within(character_count: int, limits: PdfLimits) -> None:
    if character_count > limits.max_characters:
        raise UnreadableDocument(
            f"The PDF contains more than {limits.max_characters} characters of text."
        )


def _read_pages(document: Any, limits: PdfLimits) -> list[Page]:
    page_count = len(document)
    if page_count > limits.max_pages:
        raise UnreadableDocument(f"The PDF has more than {limits.max_pages} pages.")

    pages: list[Page] = []
    raw_count = 0
    character_count = 0
    for index in range(page_count):
        page = document[index]
        text = ""
        try:
            text_page = page.get_textpage()
            try:
                # Checked before extraction, whose cost grows with the page's text.
                raw_count += text_page.count_chars()
                _require_within(raw_count, limits)
                raw_text = text_page.get_text_range()
                if raw_text:
                    text = _extract_page_text(text_page, raw_text)
            finally:
                text_page.close()
        finally:
            page.close()
        if not text:
            continue
        # Table markup can make the rendered text longer than the raw text.
        character_count += len(text)
        _require_within(character_count, limits)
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
