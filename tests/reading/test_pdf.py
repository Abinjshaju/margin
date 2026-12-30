from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import reportlab
from fastapi import HTTPException, UploadFile
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from margin.reading.pdf import PdfLimits, UnreadableDocument, read_pdf
from margin.services.ingestion import process_document

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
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


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _fact_found(fact: dict[str, Any], pages: dict[int, str]) -> bool:
    text = _normalize(pages.get(int(fact["page"]), ""))
    fact_text = _normalize(str(fact["text"]))
    if fact["kind"] == "table":
        label, separator, value = fact_text.partition(" | ")
        if not separator:
            return False
        label_index = text.find(label)
        if label_index < 0:
            return False
        value_index = text.find(value, label_index + len(label))
        return value_index >= 0 and value_index - (label_index + len(label)) <= 200
    return fact_text in text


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

    assert _fact_found(fact, pages), f"missing {fact['text']!r} on page {fact['page']}"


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


def test_soft_hyphen_at_line_end_joins_and_drops_elsewhere() -> None:
    from margin.reading.pdf import _normalize_page_text

    assert (
        _normalize_page_text("inter\u00ad\nnational co\u00adoperation")
        == "international cooperation"
    )
    pages = read_pdf(
        _pdf_with_lines("inter\u00ad", "national co\u00adoperation", font=TEST_FONT),
        PdfLimits(),
    )
    assert "international cooperation" in pages[0]["text"]
