"""Page-local character and tokenizer-aware chunk boundaries."""

import re
from bisect import bisect_left

from margin.services.records import Page
from margin.services.search.config import RetrievalConfig
from margin.services.tokens import count_tokens, shorten, token_spans


def _split_long_paragraph(text: str, page: int, chunk_size: int, overlap: int) -> list[Page]:
    chunks: list[Page] = []
    for start in range(0, len(text), max(1, chunk_size - overlap)):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append({"text": piece, "page": page})
        if start + chunk_size >= len(text):
            break
    return chunks


def _overlapping_paragraphs(previous: str, paragraph: str, size: int, overlap: int) -> list[str]:
    if len(previous) <= overlap and len(previous) + 2 + len(paragraph) <= size:
        return [previous, paragraph]
    return [paragraph]


def _chunk_characters(
    text: str, page: int, chunk_size: int = 4000, overlap: int = 300
) -> list[Page]:
    """Keep paragraphs together and preserve the existing page-local overlap."""
    cleaned_text = text.strip()
    if not cleaned_text:
        return []
    if len(cleaned_text) <= chunk_size:
        return [{"text": cleaned_text, "page": page}]
    paragraphs = [part.strip() for part in cleaned_text.split("\n\n") if part.strip()]
    chunks: list[Page] = []
    current: list[str] = []
    current_length = 0
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append({"text": "\n\n".join(current), "page": page})
            chunks.extend(_split_long_paragraph(paragraph, page, chunk_size, overlap))
            current, current_length = [], 0
            continue
        separator_length = 2 if current else 0
        if current and current_length + separator_length + len(paragraph) > chunk_size:
            chunks.append({"text": "\n\n".join(current).strip(), "page": page})
            current = _overlapping_paragraphs(current[-1], paragraph, chunk_size, overlap)
            current_length = len("\n\n".join(current))
        else:
            current.append(paragraph)
            current_length += separator_length + len(paragraph)
    if current:
        chunks.append({"text": "\n\n".join(current).strip(), "page": page})
    return chunks


def _split_tokens(
    text: str,
    limit: int,
    overlap: int,
    prefix: str = "",
    spans: list[tuple[int, int]] | None = None,
) -> list[str]:
    if spans is None:
        spans = token_spans(text)
    starts = [start for start, _ in spans]
    budget = limit - count_tokens(prefix)
    pieces: list[str] = []
    start = 0
    while start < len(text):
        position = bisect_left(starts, start)
        boundary = position + budget
        end = spans[boundary][0] if boundary < len(spans) else len(text)
        piece = shorten(text[start : max(start + 1, end)], budget)
        while piece and count_tokens(prefix + piece) > limit:
            piece = shorten(piece, count_tokens(piece) - 1)
        if not piece:
            raise ValueError("Token budget cannot fit a character beside the header")
        pieces.append(prefix + piece)
        end = start + len(piece)
        if end == len(text):
            break
        offsets = token_spans(piece)
        carry = offsets[max(0, len(offsets) - overlap)][0] if offsets else len(piece)
        start = start + carry if carry > 0 else end
    return pieces


class _Packer:
    def __init__(self, limit: int, prefix: str = "", separator: str = "\n\n") -> None:
        self.limit = limit
        self.prefix = prefix
        self.separator = separator
        self.current: list[tuple[str, int]] = []
        self.base_size = count_tokens(prefix)
        self.separator_size = count_tokens(separator)
        self.size = self.base_size
        self.pieces: list[str] = []

    def flush(self) -> None:
        if not self.current:
            return
        body = self.separator.join(text for text, _ in self.current)
        rendered = self.prefix + body
        if count_tokens(rendered) <= self.limit:
            self.pieces.append(rendered)
        else:
            self.pieces.extend(_split_tokens(body, self.limit, self.limit // 8, self.prefix))
        self.current = []
        self.size = self.base_size

    def add(self, text: str) -> None:
        spans = token_spans(text)
        size = len(spans)
        if size + self.base_size > self.limit and (
            not self.prefix or count_tokens(self.prefix + text) > self.limit
        ):
            self.flush()
            self.pieces.extend(_split_tokens(text, self.limit, self.limit // 8, self.prefix, spans))
            return
        extra = self.separator_size if self.current else 0
        if self.current and self.size + extra + size > self.limit:
            combined = self.separator.join([part for part, _ in self.current] + [text])
            actual_size = count_tokens(self.prefix + combined)
            if actual_size <= self.limit:
                self.current.append((text, size))
                self.size = actual_size
                return
            previous = self.current[-1]
            self.flush()
            if (
                not self.prefix
                and previous[1] <= self.limit // 8
                and previous[1] + self.separator_size + size <= self.limit
            ):
                self.current = [previous]
                self.size += previous[1]
            extra = self.separator_size if self.current else 0
        self.current.append((text, size))
        self.size += extra + size


def _separator_row(line: str) -> bool:
    cells = line.strip().strip("|").split("|")
    return bool(cells) and all(re.fullmatch(r":?-+:?", cell.strip()) for cell in cells)


def _blocks(text: str) -> list[tuple[str, bool]]:
    lines = text.split("\n")
    blocks: list[tuple[str, bool]] = []
    paragraph: list[str] = []
    position = 0
    while position < len(lines):
        table = (
            position + 1 < len(lines)
            and "|" in lines[position]
            and _separator_row(lines[position + 1])
        )
        if table or not lines[position].strip():
            if paragraph:
                blocks.append(("\n".join(paragraph).strip(), False))
                paragraph = []
            if table:
                end = position + 2
                while end < len(lines) and lines[end].strip() and "|" in lines[end]:
                    end += 1
                blocks.append(("\n".join(lines[position:end]), True))
                position = end
                continue
        else:
            paragraph.append(lines[position])
        position += 1
    if paragraph:
        blocks.append(("\n".join(paragraph).strip(), False))
    return blocks


def _chunk_tokens(text: str, page: int, limit: int) -> list[Page]:
    packer = _Packer(limit)
    for block, table in _blocks(text):
        lines = block.split("\n")
        header = "\n".join(lines[:2])
        if not table or count_tokens(header) > limit // 2:
            packer.add(block)
            continue
        packer.flush()
        table_packer = _Packer(limit, prefix=header + "\n", separator="\n")
        for row in lines[2:]:
            table_packer.add(row)
        table_packer.flush()
        packer.pieces.extend(table_packer.pieces or [header])
    packer.flush()
    return [{"text": piece, "page": page} for piece in packer.pieces]


def chunk_text(text: str, page: int, chunking: str) -> list[Page]:
    config = RetrievalConfig(chunking=chunking)
    if not text.strip():
        return []
    if config.token_limit is None:
        return _chunk_characters(text, page)
    return _chunk_tokens(text.strip(), page, config.token_limit)
