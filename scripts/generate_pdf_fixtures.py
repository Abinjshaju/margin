#!/usr/bin/env python3
"""Generate the repository-owned PDF reader fixtures and their manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "reading" / "fixtures"
FONT_DIR = Path(reportlab.__file__).resolve().parent / "fonts"

pdfmetrics.registerFont(TTFont("FixtureVera", str(FONT_DIR / "Vera.ttf")))


def _fact(page: int, text: str, kind: str) -> dict[str, Any]:
    return {"page": page, "text": text, "kind": kind}


def _table_fact(page: int, label: str, value: str) -> dict[str, Any]:
    return _fact(page, f"{label} | {value}", "table")


def _new_canvas(filename: Path, title: str) -> Canvas:
    canvas = Canvas(str(filename), pagesize=letter, invariant=1, pageCompression=1)
    canvas.setTitle(title)
    canvas.setAuthor("Margin")
    canvas.setSubject("Repository-owned PDF reader fixture")
    return canvas


def _draw_lines(
    canvas: Canvas, x: float, y: float, lines: Sequence[str], font: str, size: int, leading: int
) -> None:
    canvas.setFont(font, size)
    for offset, line in enumerate(lines):
        canvas.drawString(x, y - offset * leading, line)


def _ruled_table() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "ruled_table.pdf"
    rows = [
        ["Region", "Revenue", "Staff"],
        ["North", "4,820", "118"],
        ["South", "3,610", "94"],
        ["East", "5,240", "131"],
        ["West", "2,975", "77"],
        ["Central", "4,105", "102"],
        ["Coastal", "3,880", "89"],
    ]
    canvas = _new_canvas(filename, "Ruled Table Fixture")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(72, 730, "Regional Operations Summary")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 706, "The table lists the annual totals for each operating region.")
    table = Table(rows, colWidths=[140, 120, 100])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    table.wrapOn(canvas, 360, 400)
    table.drawOn(canvas, 72, 430)
    canvas.showPage()
    canvas.save()
    facts = [_table_fact(1, row[0], row[1]) for row in rows[1:]]
    return filename.name, facts


def _unruled_table() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "unruled_table.pdf"
    rows = [
        ["Item", "Quantity", "Warehouse"],
        ["Copper coils", "1,450", "Bristol"],
        ["Glass panels", "890", "Leeds"],
        ["Rubber seals", "2,310", "Derby"],
        ["Steel brackets", "675", "York"],
        ["Ceramic tiles", "1,120", "Bristol"],
        ["Timber beams", "540", "Hull"],
    ]
    canvas = _new_canvas(filename, "Unruled Table Fixture")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(72, 730, "Materials Inventory")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 706, "Quantities are counted at the end of each quarter.")
    table = Table(rows, colWidths=[170, 110, 130])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    table.wrapOn(canvas, 410, 400)
    table.drawOn(canvas, 72, 430)
    canvas.showPage()
    canvas.save()
    facts = [_table_fact(1, row[0], row[1]) for row in rows[1:]]
    return filename.name, facts


def _two_columns() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "two_columns.pdf"
    left = [
        "Northern team logged forty visits.",
        "Soil moisture rose steadily.",
        "Readings began before sunrise.",
        "Weekly maps reached the office.",
    ]
    right = [
        "Southern crew fixed twelve gauges.",
        "Farmers reported stronger yields.",
        "Review meeting set for next month.",
        "Reservoir stayed above winter target.",
    ]
    canvas = _new_canvas(filename, "Two Columns Fixture")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(72, 730, "Quarterly Field Report")
    _draw_lines(canvas, 60, 680, left, "Helvetica", 10, 18)
    _draw_lines(canvas, 320, 680, right, "Helvetica", 10, 18)
    canvas.showPage()
    canvas.save()
    facts = [_fact(1, sentence, "column") for sentence in left + right]
    return filename.name, facts


def _headings_lists() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "headings_lists.pdf"
    headings = ["Operations Handbook", "Safety Checklist", "Reporting Rules", "Equipment Notes"]
    items = {
        "Safety Checklist": [
            "Wear protective gloves before handling solvents.",
            "Inspect the emergency shower every Friday.",
            "Store flammable liquids in the marked cabinet.",
        ],
        "Reporting Rules": [
            "Send the weekly summary to the operations desk.",
            "Record every incident within twenty-four hours.",
        ],
        "Equipment Notes": [
            "Replace cracked goggles immediately.",
            "Label every spare cable before storage.",
        ],
    }
    canvas = _new_canvas(filename, "Headings and Lists Fixture")
    y = 730.0
    canvas.setFont("Helvetica-Bold", 18)
    canvas.drawString(72, y, headings[0])
    y -= 34
    for heading in headings[1:]:
        canvas.setFont("Helvetica-Bold", 14)
        canvas.drawString(72, y, heading)
        y -= 22
        canvas.setFont("Helvetica", 11)
        for item in items[heading]:
            canvas.drawString(90, y, f"• {item}")
            y -= 18
        y -= 14
    canvas.showPage()
    canvas.save()
    facts = [_fact(1, heading, "heading") for heading in headings]
    facts.extend(_fact(1, item, "text") for heading in headings[1:] for item in items[heading])
    return filename.name, facts


def _blank_page() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "blank_page.pdf"
    canvas = _new_canvas(filename, "Blank Middle Page Fixture")
    _draw_lines(
        canvas,
        72,
        700,
        [
            "Opening statement on the first page.",
            "The opening page lists three commitments.",
        ],
        "Helvetica",
        12,
        20,
    )
    canvas.showPage()
    canvas.showPage()
    _draw_lines(
        canvas,
        72,
        700,
        [
            "Closing statement on the third page.",
            "The closing page records the final approval.",
        ],
        "Helvetica",
        12,
        20,
    )
    canvas.showPage()
    canvas.save()
    facts = [
        _fact(1, "Opening statement on the first page.", "text"),
        _fact(1, "The opening page lists three commitments.", "text"),
        _fact(3, "Closing statement on the third page.", "text"),
        _fact(3, "The closing page records the final approval.", "text"),
    ]
    return filename.name, facts


def _ligatures_hyphens() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "ligatures_hyphens.pdf"
    canvas = _new_canvas(filename, "Ligatures and Hyphens Fixture")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(72, 730, "Typography Notes")
    canvas.setFont("FixtureVera", 14)
    canvas.drawString(72, 690, "The \ufb01rst \ufb02ight left the of\ufb01ce at dawn.")
    canvas.drawString(72, 656, "The \ufb02oor manager \ufb01nalized the work\ufb02ow.")
    canvas.drawString(72, 610, "This is an experi-")
    canvas.drawString(72, 592, "mental measurement of daily output.")
    canvas.drawString(72, 560, "The extra-")
    canvas.drawString(72, 542, "ordinary result surprised every observer.")
    canvas.showPage()
    canvas.save()
    facts = [
        _fact(1, "The first flight left the office at dawn.", "text"),
        _fact(1, "The floor manager finalized the workflow.", "text"),
        _fact(1, "This is an experimental measurement of daily output.", "text"),
        _fact(1, "The extraordinary result surprised every observer.", "text"),
    ]
    return filename.name, facts


def _rotated_page() -> tuple[str, list[dict[str, Any]]]:
    filename = FIXTURES / "rotated_page.pdf"
    canvas = _new_canvas(filename, "Rotated Page Fixture")
    canvas.setPageRotation(90)
    _draw_lines(
        canvas,
        72,
        500,
        [
            "The rotated notice confirms the archive schedule.",
            "Review the rotated page for the inspection date.",
            "All rotated entries are due on Thursday.",
        ],
        "Helvetica",
        12,
        22,
    )
    canvas.showPage()
    canvas.save()
    facts = [
        _fact(1, "The rotated notice confirms the archive schedule.", "text"),
        _fact(1, "Review the rotated page for the inspection date.", "text"),
        _fact(1, "All rotated entries are due on Thursday.", "text"),
    ]
    return filename.name, facts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    builders = [
        _ruled_table,
        _unruled_table,
        _two_columns,
        _headings_lists,
        _blank_page,
        _ligatures_hyphens,
        _rotated_page,
    ]
    documents: list[dict[str, Any]] = []
    for builder in builders:
        name, facts = builder()
        path = FIXTURES / name
        documents.append({"file": name, "sha256": _sha256(path), "facts": facts})
    manifest = {
        "generator": "scripts/generate_pdf_fixtures.py",
        "license": "Repository-owned fixture generated with reportlab; Apache-2.0",
        "documents": documents,
    }
    manifest_path = FIXTURES / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(len(document["facts"]) for document in documents)
    print(f"Wrote {len(documents)} PDFs and {total} facts to {FIXTURES}")


if __name__ == "__main__":
    main()
