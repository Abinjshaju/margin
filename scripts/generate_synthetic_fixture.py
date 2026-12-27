#!/usr/bin/env python3
"""Generate Margin's repository-owned synthetic RAG benchmark PDF."""

from collections.abc import Sequence
from pathlib import Path

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests" / "fixtures" / "margin-synthetic-benchmark.pdf"
BRAND = colors.HexColor("#185C4A")
INK = colors.HexColor("#232826")
MUTED = colors.HexColor("#66706C")
PALE = colors.HexColor("#E7F0EC")
FONT_DIR = Path(reportlab.__file__).resolve().parent / "fonts"

pdfmetrics.registerFont(TTFont("MarginSans", str(FONT_DIR / "Vera.ttf")))
pdfmetrics.registerFont(TTFont("MarginSans-Bold", str(FONT_DIR / "VeraBd.ttf")))
pdfmetrics.registerFontFamily("MarginSans", normal="MarginSans", bold="MarginSans-Bold")


def footer(canvas: Canvas, document: SimpleDocTemplate) -> None:
    """Draw the page footer rule and page number."""
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D5DDD9"))
    canvas.line(0.7 * inch, 0.52 * inch, 7.8 * inch, 0.52 * inch)
    canvas.setFont("MarginSans", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.7 * inch, 0.34 * inch, "Arbor Dynamics - fictional benchmark data")
    canvas.drawRightString(7.8 * inch, 0.34 * inch, f"Page {document.page}")
    canvas.restoreState()


def metric_table(rows: Sequence[Sequence[str]]) -> Table:
    """Build a styled financial metrics table."""
    table = Table(rows, colWidths=[2.65 * inch, 1.45 * inch, 1.45 * inch, 1.45 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "MarginSans-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "MarginSans-Bold"),
                ("FONTNAME", (1, 1), (-1, -1), "MarginSans"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5D0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _build_styles() -> StyleSheet1:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            fontName="MarginSans-Bold",
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=20,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Kicker",
            parent=styles["Heading3"],
            fontName="MarginSans-Bold",
            textColor=BRAND,
            fontSize=9,
            leading=12,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            fontName="MarginSans-Bold",
            textColor=INK,
            fontSize=22,
            leading=26,
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subsection",
            parent=styles["Heading2"],
            fontName="MarginSans-Bold",
            textColor=BRAND,
            fontSize=13,
            leading=17,
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyClean",
            parent=styles["BodyText"],
            fontName="MarginSans",
            textColor=INK,
            fontSize=10,
            leading=15,
            spaceAfter=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallMuted",
            parent=styles["BodyText"],
            fontName="MarginSans",
            textColor=MUTED,
            fontSize=8,
            leading=11,
        )
    )
    return styles


def _page_one(styles: StyleSheet1) -> list[Flowable]:
    return [
        Spacer(1, 0.55 * inch),
        Paragraph("MARGIN SYNTHETIC BENCHMARK", styles["Kicker"]),
        Paragraph("Arbor Dynamics<br/>2026 Field Operations Brief", styles["TitleCenter"]),
        Paragraph(
            "A fictional document created to exercise citation-grounded "
            "PDF retrieval. All organizations, products, people, and "
            "figures in this report are invented.",
            styles["BodyClean"],
        ),
        Spacer(1, 0.18 * inch),
        Paragraph("Quarter highlights", styles["Subsection"]),
        Paragraph(
            "Arbor Dynamics launched the <b>Canopy autonomous shuttle</b> "
            "in <b>Meridian</b> and <b>Redwood Harbor</b> on April 14, "
            "2026. The initial service operates within mapped university "
            "and hospital districts.",
            styles["BodyClean"],
        ),
        Paragraph(
            "The company also completed the final design of its <b>Fern-3 "
            "inference processor</b> in April. Pilot silicon is scheduled "
            "for validation during the third quarter.",
            styles["BodyClean"],
        ),
        Paragraph(
            "The launch and processor facts deliberately use uncommon "
            "fictional names so retrieval quality can be measured without "
            "relying on outside knowledge.",
            styles["SmallMuted"],
        ),
        PageBreak(),
    ]


def _page_two(styles: StyleSheet1) -> list[Flowable]:
    return [
        Paragraph("FINANCIAL REVIEW", styles["Kicker"]),
        Paragraph("Quarterly operating results", styles["Section"]),
        Paragraph(
            "Amounts are fictional and shown in USD millions except "
            "percentages and inventory days.",
            styles["BodyClean"],
        ),
        metric_table(
            [
                ["Metric", "Q1 2025", "Q4 2025", "Q1 2026"],
                ["Mobility revenue", "$840", "$1,120", "$1,092"],
                ["Energy systems revenue", "$310", "$380", "$405"],
                ["Total revenue", "$1,150", "$1,500", "$1,497"],
                ["Gross profit", "$276", "$360", "$389"],
                ["Field-unit inventory days", "31", "26", "22"],
            ]
        ),
        Spacer(1, 0.18 * inch),
        Paragraph(
            "Mobility revenue increased from $840 million to <b>$1,092 "
            "million</b>, representing <b>30 percent year-over-year "
            "growth</b>. Field-unit inventory ended the quarter at <b>22 "
            "days of supply</b>.",
            styles["BodyClean"],
        ),
        Paragraph(
            "Numbers in this table intentionally require the system to "
            "distinguish quarterly columns and connect a value with the "
            "narrative growth calculation.",
            styles["SmallMuted"],
        ),
        PageBreak(),
    ]


def _page_three(styles: StyleSheet1) -> list[Flowable]:
    return [
        Paragraph("MANUFACTURING AND ENERGY", styles["Kicker"]),
        Paragraph("Expansion programs", styles["Section"]),
        Paragraph("Northline assembly", styles["Subsection"]),
        Paragraph(
            "The Northline facility in <b>Oregon</b> is in <b>equipment "
            "installation</b>. Its planned annual capacity is <b>240,000 "
            "Canopy shuttles</b>. Validation builds are expected after "
            "utilities commissioning.",
            styles["BodyClean"],
        ),
        Paragraph("Sunfield assembly", styles["Subsection"]),
        Paragraph(
            "The Sunfield facility in <b>Arizona</b> remains <b>under "
            "construction</b>. Its planned annual capacity is <b>600,000 "
            "Canopy shuttles</b>. The larger site will add battery-module "
            "production in a later phase.",
            styles["BodyClean"],
        ),
        Paragraph("DappleGrid module", styles["Subsection"]),
        Paragraph(
            "The new DappleGrid solar module divides each panel into "
            "<b>24 independent power zones</b>. A shaded zone can reduce "
            "its own output without throttling the remaining zones. "
            "Compared with the prior eight-zone design, the module "
            "provides <b>three times the shade isolation</b>.",
            styles["BodyClean"],
        ),
        Paragraph(
            "The facility facts are separated into distinct sections so "
            "an answer about the program must synthesize location, "
            "status, and capacity.",
            styles["SmallMuted"],
        ),
        PageBreak(),
    ]


def _page_four(styles: StyleSheet1) -> list[Flowable]:
    return [
        Paragraph("AUTONOMY PLATFORM", styles["Kicker"]),
        Paragraph("Canopy Navigator 6.2", styles["Section"]),
        Paragraph(
            "Navigator 6.2 introduced a <b>dual-path vision encoder</b>. "
            "A wide-context path models road geometry while a "
            "high-resolution path preserves small pedestrian and signal "
            "features. A learned fusion layer combines both "
            "representations before trajectory planning.",
            styles["BodyClean"],
        ),
        Paragraph(
            "Training now uses <b>reinforcement learning from safety "
            "interventions</b> to emphasize rare recovery behavior. The "
            "release also includes a rewritten <b>graph compiler</b> that "
            "fuses recurrent operations and reduces median inference "
            "latency by <b>18 percent</b> on the Fern-2 processor.",
            styles["BodyClean"],
        ),
        Paragraph(
            "Together, these changes improve visual detail, "
            "recovery-policy training, and runtime efficiency. This dense "
            "passage is intended to test whether a grounded summary "
            "preserves all three architectural advances without inventing "
            "unsupported capabilities.",
            styles["BodyClean"],
        ),
        Spacer(1, 0.25 * inch),
        Paragraph("Fixture notice", styles["Subsection"]),
        Paragraph(
            "Copyright 2026 Abin J Shaju. This synthetic report is "
            "distributed under the repository's Apache License 2.0. It is "
            "test data, not financial guidance or a description of a real "
            "company.",
            styles["SmallMuted"],
        ),
    ]


def _build_story(styles: StyleSheet1) -> list[Flowable]:
    return [
        *_page_one(styles),
        *_page_two(styles),
        *_page_three(styles),
        *_page_four(styles),
    ]


def build(output: Path = OUTPUT) -> Path:
    """Build the synthetic benchmark PDF at output and return its path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    story = _build_story(styles)
    document = SimpleDocTemplate(
        str(output),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Arbor Dynamics 2026 Field Operations Brief",
        author="Abin J Shaju",
        subject="Synthetic RAG benchmark fixture",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)
    return output


if __name__ == "__main__":
    build()
