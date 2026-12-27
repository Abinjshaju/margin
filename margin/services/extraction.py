"""Page-preserving PDF text extraction with a plain-text fallback."""

import logging
from collections.abc import Callable, Iterator
from typing import Protocol, cast

import pymupdf as fitz
import pymupdf4llm
from fastapi import HTTPException

from margin.services.records import Page

logger = logging.getLogger(__name__)


class _PdfPage(Protocol):
    def get_text(self, option: str) -> str: ...


class _PdfDocument(Protocol):
    def __iter__(self) -> Iterator[_PdfPage]: ...

    def close(self) -> None: ...


# PyMuPDF's Document constructor and iteration lack complete type annotations.
_open_pdf = cast(Callable[..., _PdfDocument], fitz.open)

def extract_pages(file_bytes: bytes) -> list[Page]:
    (
        'Extracts structured Markdown and tables using pymupdf4llm '
        'while preserving page boundaries.'
    )
    try:
        doc = _open_pdf(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    pages: list[Page] = []

    # Attempt layout-aware markdown extraction (preserves tables and headers)
    try:
        md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False, force_ocr=False)
        for page_idx, p_data in enumerate(md_pages):
            text = (p_data.get("text") or "").strip()
            if text:
                pages.append({"page": page_idx + 1, "text": text})
    except Exception:
        logger.warning("Layout extraction failed; falling back to plain text", exc_info=True)
        # Graceful fallback to PyMuPDF standard extraction
        pages = []
        for page_idx, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_idx + 1, "text": text})

    doc.close()
    return pages



