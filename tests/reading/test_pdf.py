from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
import reportlab
from fastapi import HTTPException, UploadFile
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from margin.reading.pdf import PdfLimits, UnreadableDocument, _normalize_page_text, read_pdf
from margin.services.generation import _evidence_snippet
from margin.services.ingestion import process_document
from tests.reading.facts import fact_found

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
SNIPPETS = ROOT / "frontend" / "src" / "pdfSnippets.json"
TEST_FONT = "TestVera"
pdfmetrics.registerFont(
    TTFont(TEST_FONT, str(Path(reportlab.__file__).resolve().parent / "fonts" / "Vera.ttf"))
)
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
FACTS = [
    pytest.param(document["file"], fact, id=f"{document['file']}:p{fact['page']}:{fact['kind']}")
    for document in MANIFEST["documents"]
    for fact in document["facts"]
]


def _markdown_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _pdf_with_lines(*lines: str, font: str = "Helvetica") -> bytes:
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792))
    canvas.setFont(font, 14)
    for index, line in enumerate(lines):
        canvas.drawString(72, 700 - index * 24, line)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _encrypted_pdf() -> bytes:
    buffer = BytesIO()
    encryption = StandardEncryption(
        "user-secret",
        ownerPassword="owner-secret",
        canPrint=0,
        canCopy=0,
        canModify=0,
        canAnnotate=0,
    )
    canvas = Canvas(buffer, encrypt=encryption)
    canvas.drawString(72, 720, "Encrypted fixture text")
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


@pytest.mark.parametrize(("filename", "fact"), FACTS)
def test_every_expected_fact_is_on_its_page(filename: str, fact: dict[str, Any]) -> None:
    pages = {
        page["page"]: page["text"]
        for page in read_pdf((FIXTURES / filename).read_bytes(), PdfLimits())
    }

    assert fact_found(fact, pages), f"missing {fact['text']!r} on page {fact['page']}"


def test_comparison_script_finds_every_fact_when_run_on_its_own() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_pdf_readers.py"), "--json"],
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        text=True,
    )
    results = json.loads(completed.stdout)["results"]

    assert sum(result["found"] for result in results) == len(FACTS)


def test_blank_page_keeps_later_page_numbers() -> None:
    pages = read_pdf((FIXTURES / "blank_page.pdf").read_bytes(), PdfLimits())

    assert [page["page"] for page in pages] == [1, 3]
    assert "Opening statement on the first page." in pages[0]["text"]
    assert "Closing statement on the third page." in pages[1]["text"]


def test_encrypted_pdf_is_rejected_with_a_reason() -> None:
    with pytest.raises(UnreadableDocument) as error:
        read_pdf(_encrypted_pdf(), PdfLimits())

    assert isinstance(error.value, ValueError)
    assert "encrypted" in error.value.reason.lower()
    assert "secret" not in error.value.reason.lower()


def test_damaged_pdf_is_rejected_with_a_reason() -> None:
    with pytest.raises(UnreadableDocument) as error:
        read_pdf(b"%PDF-1.7\n1 0 obj\n<< /Broken", PdfLimits())

    assert isinstance(error.value, ValueError)
    assert error.value.reason
    assert "damaged" in error.value.reason.lower()


def test_too_many_pages_is_rejected() -> None:
    with pytest.raises(UnreadableDocument) as error:
        read_pdf((FIXTURES / "blank_page.pdf").read_bytes(), PdfLimits(max_pages=2))

    assert "page" in error.value.reason.lower()
    assert "2" in error.value.reason


def test_ingestion_reports_unreadable_pdf_as_http_400() -> None:
    upload = UploadFile(
        filename="damaged.pdf",
        file=BytesIO(b"%PDF-1.7\n1 0 obj\n<< /Broken"),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(process_document(upload))

    assert error.value.status_code == 400
    assert "damaged" in str(error.value.detail).lower()


@pytest.mark.parametrize(
    ("filename", "row"),
    [
        ("ruled_table.pdf", ["North", "4,820", "118"]),
        ("unruled_table.pdf", ["Copper coils", "1,450", "Bristol"]),
    ],
)
def test_tables_become_markdown_rows(filename: str, row: list[str]) -> None:
    pages = read_pdf((FIXTURES / filename).read_bytes(), PdfLimits())
    lines = [line.strip() for line in pages[0]["text"].splitlines() if line.strip()]

    assert any(_markdown_cells(line) == row for line in lines)
    assert any(
        all(re.fullmatch(r"-{3,}", cell) for cell in _markdown_cells(line)) for line in lines
    )


def test_word_split_at_line_end_is_joined() -> None:
    pages = read_pdf(
        _pdf_with_lines("This is an experi-", "mental measurement of daily output."),
        PdfLimits(),
    )

    assert "This is an experimental measurement of daily output." in pages[0]["text"]


def test_hyphen_inside_a_line_stays() -> None:
    pages = read_pdf(
        _pdf_with_lines("A well-known fact stays hyphenated."),
        PdfLimits(),
    )

    assert "well-known" in pages[0]["text"]


def test_ligatures_become_plain_letters() -> None:
    pages = read_pdf(
        _pdf_with_lines(
            "The \ufb01rst \ufb02ight left the of\ufb01ce.",
            font=TEST_FONT,
        ),
        PdfLimits(),
    )

    text = pages[0]["text"]
    assert "The first flight left the office." in text
    assert not any("\ufb00" <= character <= "\ufb06" for character in text)


def test_superscripts_are_kept() -> None:
    pages = read_pdf(
        _pdf_with_lines("Area 12 m\u00b2 and volume 3 m\u00b3.", font=TEST_FONT),
        PdfLimits(),
    )

    text = pages[0]["text"]
    assert "12 m²" in text
    assert "3 m³" in text


def test_reading_stays_under_150_mb() -> None:
    script = """
import json
import resource
import sys
from pathlib import Path
from margin.reading import PdfLimits, read_pdf

fixtures = Path(sys.argv[1])
for path in sorted(fixtures.glob("*.pdf")):
    read_pdf(path.read_bytes(), PdfLimits())
usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mib = usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024
print(json.dumps({"peak_mib": round(peak_mib, 1)}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(FIXTURES)],
        check=True,
        capture_output=True,
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        text=True,
    )
    peak_mib = json.loads(completed.stdout.strip().splitlines()[-1])["peak_mib"]

    assert peak_mib < 150, f"reading fixtures peaked at {peak_mib} MiB"


def test_pdf_that_only_forbids_printing_is_read() -> None:
    buffer = BytesIO()
    encryption = StandardEncryption(
        "",
        ownerPassword="owner-secret",
        canPrint=0,
        canCopy=0,
        canModify=0,
        canAnnotate=0,
    )
    c = Canvas(buffer, encrypt=encryption)
    c.drawString(72, 720, "Owner-only restricted text")
    c.showPage()
    c.save()

    pages = read_pdf(buffer.getvalue(), PdfLimits())
    assert len(pages) == 1
    assert "Owner-only restricted text" in pages[0]["text"]


def test_pdf_that_needs_a_password_is_rejected() -> None:
    with pytest.raises(UnreadableDocument) as error:
        read_pdf(_encrypted_pdf(), PdfLimits())
    assert "encrypted" in error.value.reason.lower()


def test_justified_prose_is_not_a_table() -> None:
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=(612, 792))
    c.setFont("Helvetica", 10)
    rows = [
        [
            (72, "ambient"),
            (135, "ventilation"),
            (215, "rates"),
            (265, "above"),
            (315, "12"),
            (350, "ACH"),
        ],
        [
            (72, "reduced"),
            (142, "peak"),
            (198, "particulate"),
            (280, "load"),
            (322, "by"),
            (355, "38%."),
        ],
        [
            (72, "ambient"),
            (132, "filtering"),
            (212, "lowered"),
            (268, "ozone"),
            (318, "by"),
            (348, "19%."),
        ],
        [
            (72, "exhaust"),
            (140, "airflow"),
            (208, "exceeded"),
            (272, "target"),
            (325, "in"),
            (352, "tests."),
        ],
    ]
    for idx, words in enumerate(rows):
        y = 700 - idx * 16
        for x, word in words:
            c.drawString(x, y, word)
    c.showPage()
    c.save()

    pages = read_pdf(buffer.getvalue(), PdfLimits())
    text = pages[0]["text"]
    assert "|" not in text
    assert "ambient ventilation rates above 12 ACH" in text
    assert "reduced peak particulate load by 38%." in text


def test_table_with_right_aligned_numbers_is_kept() -> None:
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=(612, 792))
    c.setFont("Helvetica", 10)
    rows = [
        ("Region", "Revenue", "Units"),
        ("North America", "4,820", "118"),
        ("Europe", "3,140", "94"),
        ("Asia Pacific", "2,650", "81"),
    ]
    for idx, (col1, col2, col3) in enumerate(rows):
        y = 700 - idx * 16
        c.drawString(72, y, col1)
        c.drawRightString(280, y, col2)
        c.drawRightString(360, y, col3)
    c.showPage()
    c.save()

    pages = read_pdf(buffer.getvalue(), PdfLimits())
    lines = [line.strip() for line in pages[0]["text"].splitlines() if line.strip()]
    assert any(_markdown_cells(line) == ["North America", "4,820", "118"] for line in lines)


def _pdf_with_words(
    *rows: list[tuple[float, str]], font_size: int = 10, leading: int = 16
) -> bytes:
    """Draw each row's (x, text) pairs on one line, top to bottom, on a tall enough page."""
    buffer = BytesIO()
    height = max(792, len(rows) * leading + 40)
    canvas = Canvas(buffer, pagesize=(612, height))
    canvas.setFont("Helvetica", font_size)
    for index, words in enumerate(rows):
        for x, word in words:
            canvas.drawString(x, height - 20 - index * leading, word)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _page_lines(contents: bytes) -> list[str]:
    return read_pdf(contents, PdfLimits())[0]["text"].splitlines()


def test_page_over_the_character_limit_is_rejected_before_its_text_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never_extract(*args: object, **kwargs: object) -> str:
        raise AssertionError("text was extracted from a page over the limit")

    monkeypatch.setattr(pdfium.PdfTextPage, "get_text_range", never_extract)

    with pytest.raises(UnreadableDocument) as error:
        read_pdf(_pdf_with_lines("More than ten characters."), PdfLimits(max_characters=10))

    assert "characters" in error.value.reason


def test_reading_time_grows_linearly_with_aligned_lines() -> None:
    def seconds_to_read(line_count: int) -> float:
        contents = _pdf_with_words(*[[(72, "aaaa"), (300, "bbbb")]] * line_count)
        timings = []
        for _ in range(2):
            started = time.perf_counter()
            lines = _page_lines(contents)
            timings.append(time.perf_counter() - started)
            assert len(lines) == line_count + 1
        return min(timings)

    half = seconds_to_read(4000)

    assert seconds_to_read(8000) < 1.5 * 2 * half


@pytest.mark.parametrize(
    ("first", "second", "joined"),
    [
        ("Cases of COVID-", "19 rose again.", "Cases of COVID-19 rose again."),
        ("The Anglo-", "Saxon period.", "The Anglo-Saxon period."),
        ("The period 2010-", "2015 was studied.", "The period 2010-2015 was studied."),
    ],
)
def test_line_end_hyphen_stays_unless_a_lowercase_letter_follows(
    first: str, second: str, joined: str
) -> None:
    assert _page_lines(_pdf_with_lines(first, second)) == [joined]


@pytest.mark.parametrize(
    "markers",
    [("1.", "2.", "3."), ("1)", "2)", "3)"), ("a.", "b.", "c."), ("•", "•", "•"), ("-", "-", "-")],
)
def test_list_with_a_gap_after_its_markers_is_not_a_table(markers: tuple[str, ...]) -> None:
    items = ["Open the valve", "Check the gauge", "Close the valve"]
    rows = [[(72, marker), (100, item)] for marker, item in zip(markers, items, strict=True)]

    lines = _page_lines(_pdf_with_words(*rows))

    assert lines == [f"{marker} {item}" for marker, item in zip(markers, items, strict=True)]


def _cost_rows(*extra: list[tuple[float, str]]) -> list[list[tuple[float, str]]]:
    named = [("Name", "Cost", "Site"), ("Pump", "410", "York"), ("Valve", "220", "Hull")]
    rows = [list(zip((72, 250, 400), row, strict=True)) for row in named]
    return [*rows, *extra]


def test_wrapped_cell_continues_the_row_above() -> None:
    rows = _cost_rows(
        [(72, "assembly")],
        [(72, "Seal"), (250, "130"), (400, "Leeds")],
    )

    lines = _page_lines(_pdf_with_words(*rows))

    assert "| Valve assembly | 220 | Hull |" in lines
    assert "| Seal | 130 | Leeds |" in lines
    assert sum("---" in line for line in lines) == 1


@pytest.mark.parametrize(
    "following",
    [
        [[(72, "Totals are provisional.")]],
        [
            [(72, "This sentence is far too wide to be part of the first column of the table.")],
            [(72, "Seal"), (250, "130"), (400, "Leeds")],
        ],
    ],
)
def test_prose_beside_a_table_is_not_taken_into_a_cell(
    following: list[list[tuple[float, str]]],
) -> None:
    lines = _page_lines(_pdf_with_words(*_cost_rows(*following)))

    assert "| Valve | 220 | Hull |" in lines
    assert following[0][0][1] in lines


def test_joiner_characters_that_shape_words_are_kept() -> None:
    word = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"

    assert _normalize_page_text(f"{word} \u200d \u200b") == f"{word} \u200d"


def test_lost_character_layout_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(pdfium.PdfTextPage, "get_text_range", lambda self: "Shorter.")

    assert _page_lines(_pdf_with_lines("Some text on the page.")) == ["Shorter."]
    assert "layout" in caplog.text


def test_columns_are_read_one_after_the_other() -> None:
    facts = next(d for d in MANIFEST["documents"] if d["file"] == "two_columns.pdf")["facts"]
    text = read_pdf((FIXTURES / "two_columns.pdf").read_bytes(), PdfLimits())[0]["text"]

    positions = [text.index(fact["text"]) for fact in facts]

    assert positions == sorted(positions)


def _cited_snippets() -> list[dict[str, Any]]:
    """What the app would cite for each fact, from the reader's own page text."""
    cited = []
    for document in MANIFEST["documents"]:
        contents = (FIXTURES / document["file"]).read_bytes()
        pages = {page["page"]: page["text"] for page in read_pdf(contents, PdfLimits())}
        for fact in document["facts"]:
            snippet = _evidence_snippet(pages[fact["page"]], fact["text"])
            assert fact_found(fact, {fact["page"]: snippet}), f"not cited: {fact['text']!r}"
            cited.append(
                {
                    "file": document["file"],
                    "page": fact["page"],
                    "kind": fact["kind"],
                    "fact": fact["text"],
                    "snippet": snippet,
                }
            )
    return cited


def test_viewer_test_uses_the_snippets_the_app_would_cite() -> None:
    generated = json.dumps(_cited_snippets(), indent=2, ensure_ascii=False) + "\n"
    if not SNIPPETS.exists():
        SNIPPETS.write_text(generated, encoding="utf-8")
        pytest.fail(f"{SNIPPETS.name} was missing and has been written; run the test again")

    assert SNIPPETS.read_text(encoding="utf-8") == generated, (
        f"{SNIPPETS.name} is out of date: delete it and run this test twice"
    )


def test_soft_hyphen_at_line_end_joins_and_drops_elsewhere() -> None:
    assert (
        _normalize_page_text("inter\u00ad\nnational co\u00adoperation")
        == "international cooperation"
    )
    pages = read_pdf(
        _pdf_with_lines("inter\u00ad", "national co\u00adoperation", font=TEST_FONT),
        PdfLimits(),
    )
    assert "international cooperation" in pages[0]["text"]
