# PDF reader evaluation

Date: 2026-12-30. The spec rule was fixed before the candidates ran: on the fixture PDFs the replacement must find every fact that today's reader finds, on the right page. The lightest passing candidate wins; if none passes, PyMuPDF stays behind `margin.reading.read_pdf`.

## Fixtures and method

- `scripts/generate_pdf_fixtures.py` generates seven repository-owned PDFs with reportlab (Apache-2.0) and writes `tests/reading/fixtures/manifest.json` with SHA-256 hashes and 42 facts: a ruled table, an unruled table, two columns, headings with lists, a blank page between text pages, ligatures with hyphenated line ends, and a rotated page.
- Table facts are `label | value`; both strings must appear in order within 200 characters on the fact's page. Other facts are matched on the page after joining whitespace.
- `scripts/compare_pdf_readers.py` runs each reader in a fresh Python process per document and records facts found, extraction seconds (including the library import in that fresh process), and peak RSS (`ru_maxrss`).
- The baseline was recorded before either candidate ran. Versions: PyMuPDF 1.28.2, PyMuPDF4LLM 1.28.2, pypdfium2 5.16.1, pdfplumber 0.11.11; Python 3.14.9.

## Results

### Baseline: today's reader (`margin.services.extraction`)

| Document | Facts | Seconds | Peak MiB |
| --- | ---: | ---: | ---: |
| ruled_table.pdf | 6/6 | 0.4300 | 333.8 |
| unruled_table.pdf | 6/6 | 0.4226 | 331.8 |
| two_columns.pdf | 8/8 | 0.3958 | 293.4 |
| headings_lists.pdf | 11/11 | 0.4013 | 293.5 |
| blank_page.pdf | 4/4 | 0.4804 | 410.2 |
| ligatures_hyphens.pdf | 4/4 | 0.3993 | 293.2 |
| rotated_page.pdf | 0/3 | 0.3977 | 293.2 |
| **Total** | **39/42** | **2.9271** | **410.2** |

The baseline missed the three rotated-page facts: PyMuPDF4LLM returns an empty layout page for rotated content, and the old reader only fell back on an exception, not on an empty page.

### Candidate 1: pypdfium2 text

| Document | Facts | Seconds | Peak MiB |
| --- | ---: | ---: | ---: |
| ruled_table.pdf | 6/6 | 0.0286 | 36.8 |
| unruled_table.pdf | 6/6 | 0.0245 | 36.7 |
| two_columns.pdf | 8/8 | 0.0246 | 36.6 |
| headings_lists.pdf | 11/11 | 0.0244 | 36.7 |
| blank_page.pdf | 4/4 | 0.0241 | 36.0 |
| ligatures_hyphens.pdf | 2/4 | 0.0246 | 36.9 |
| rotated_page.pdf | 3/3 | 0.0243 | 36.0 |
| **Total** | **40/42** | **0.1751** | **36.9** |

Missing: `This is an experimental measurement of daily output.` and `The extraordinary result surprised every observer.` (hyphenated line ends). It found the rotated-page facts the baseline missed, but it missed facts the baseline finds, so it fails the rule.

### Candidate 2: pdfplumber with `extract_tables` as Markdown

| Document | Facts | Seconds | Peak MiB |
| --- | ---: | ---: | ---: |
| ruled_table.pdf | 6/6 | 0.0363 | 40.4 |
| unruled_table.pdf | 6/6 | 0.0345 | 40.5 |
| two_columns.pdf | 8/8 | 0.0345 | 40.5 |
| headings_lists.pdf | 11/11 | 0.0360 | 40.7 |
| blank_page.pdf | 4/4 | 0.0336 | 40.1 |
| ligatures_hyphens.pdf | 2/4 | 0.0350 | 40.3 |
| rotated_page.pdf | 3/3 | 0.0328 | 40.1 |
| **Total** | **40/42** | **0.2427** | **40.7** |

Missing the same two hyphenated line-end facts. Tables were written as Markdown rows. It also fails the rule.

## Decision

No candidate passes: both candidates miss hyphenated line-end facts that today's reader finds. pypdfium2 was lighter, but the rule is a gate, not a trade-off. PyMuPDF/PyMuPDF4LLM stays behind `read_pdf`.

`margin/reading/pdf.py` wraps that reader with `PdfLimits`, `UnreadableDocument` reasons, and a per-page plain PyMuPDF fallback when layout Markdown is empty. With that fallback the manifests' facts are all found (42/42), including the rotated page. Docling was not installed or evaluated.

To reproduce: `uv run python scripts/compare_pdf_readers.py --reader baseline|pypdfium2|pdfplumber`. `baseline` requires PyMuPDF and PyMuPDF4LLM, which remain installed because no candidate passed.

## Round 2

The Round 1 comparison above stays as recorded; its baseline numbers were made at commit `4e688cf`. Two new facts drive this round: the import worker has a 250 MB limit, and the baseline peaked at 410.2 MiB, so keeping it breaks that fixed limit. The rule and the 42 facts are unchanged, and the rule now judges the replacement reader including our own code around the library.

Raw readers failed the rule: raw pypdfium2 still finds 40/42 facts and misses the two hyphenated line-end facts from Round 1. `margin/reading/pdf.py` now uses pypdfium2 plus our own handling:

- Join words split at line ends. PDFium marks the break in the fixture with `U+FFFE` and no newline, so removing that mark restores the word. For a plain `-` at a line end, join only when a letter precedes it and a lowercase letter starts the next line. A hyphen inside a line stays. A genuine compound broken at its hyphen (for example `well-` followed by `known`) may lose its hyphen; this is noted in the code comment and here.
- Normalise `CRLF` and `CR` line endings to `LF`, map only `U+FB00`–`U+FB06` ligatures through NFKC so superscripts such as `²` stay, and remove other control characters while turning tabs into spaces.
- Detect aligned table columns from pypdfium2 character boxes and emit Markdown rows with a `---` separator.
- Enforce page and character limits, omit blank pages while keeping 1-indexed page numbers, and map encrypted or damaged files to safe `UnreadableDocument` reasons.

### Replacement reader: pypdfium2 plus join, normalisation, and tables

Fresh Python process per document, pypdfium2 5.16.1, Python 3.14.9; seconds include imports and our handling.

| Document | Facts | Seconds | Peak MiB |
| --- | ---: | ---: | ---: |
| ruled_table.pdf | 6/6 | 0.0361 | 37.6 |
| unruled_table.pdf | 6/6 | 0.0319 | 37.7 |
| two_columns.pdf | 8/8 | 0.0321 | 37.4 |
| headings_lists.pdf | 11/11 | 0.0319 | 37.7 |
| blank_page.pdf | 4/4 | 0.0312 | 36.7 |
| ligatures_hyphens.pdf | 4/4 | 0.0316 | 37.6 |
| rotated_page.pdf | 3/3 | 0.0309 | 36.8 |
| **Total** | **42/42** | **0.2257** | **37.7** |

For comparison, raw pypdfium2 in fresh processes this round found 40/42 facts (0.2113 s total, 36.8 MiB peak), missing the same two hyphenated line-end facts. The replacement reader passes all 42 facts, including the rotated page and both hyphenated facts. Its 37.7 MiB peak is far below the 150 MB test threshold and the 250 MB worker limit.

PyMuPDF, PyMuPDF4LLM, pdfplumber, `margin/services/extraction.py`, and the PyMuPDF warning filters were removed, and `uv lock --offline` updated the lock. `scripts/compare_pdf_readers.py` now runs `--reader reader` (this implementation) and `--reader pypdfium2` (raw pypdfium2); the removed readers' options are gone.

A second set of documents, written by another author, is reported below.

## Unseen documents

A second set of eight documents with 69 facts was written by another author before this reader was finished and was not shown to its author:

- **Old reader (`margin.services.extraction`)**: 46/69 facts found (18 of its 23 misses came from one justified page that it read as a table).
- **New reader (`margin.reading.pdf`)**: 67/69 facts found; both misses are compounds broken at their own hyphen (`cost-effective` and `twenty-four`).

The counts were first taken before the last changes to the reader (stricter table detection, owner-only passwords, soft hyphens) and were the same afterwards. They have not yet been rerun after round 4.

## Round 4

A review led to these changes. The comparison tables above were measured before them.

- A hyphen at a line end is removed only between a letter and a lowercase letter. Otherwise it stays and the line break goes (`COVID-19`, `Anglo-Saxon`, `2010-2015`).
- A block whose first column holds only list markers is read as a list, not a table.
- A wrapped line inside a table continues the cell above it.
- Table detection takes linear time, and the character limit is checked before a page's text is extracted.
- The viewer marks text shorter than six characters only where it matches whole words.

## Known limits

- Columns drawn row by row come out interleaved: PDFium returns each row as one line, and the reader does not rebuild columns. With three or more aligned rows they are written as a table.
- Justified lines with a single wide gap each look like a two-column table.
- A table row with an empty cell ends the table; if fewer than three rows precede or follow it, they stay plain lines. A cell that wraps in the last row is not joined.
- A compound broken at its own hyphen before a lowercase letter (`cost-` / `effective`) loses the hyphen.
