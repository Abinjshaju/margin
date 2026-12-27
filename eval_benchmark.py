#!/usr/bin/env python3
"""
RAG Accuracy & Retrieval Evaluation Suite

Evaluates 4 levels of retrieval and generation accuracy on a fictional document:
- Level 1: Direct Fact Retrieval
- Level 2: Table Data Extraction
- Level 3: Multi-Hop Synthesis
- Level 4: Dense Technical Summarization
"""

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from fastapi import UploadFile

from margin.models.schemas import ChatRequest, CitationReference
from margin.routes.chat import chat
from margin.services.ingestion import process_document

load_dotenv()

TEST_PDF = Path(__file__).parent / "tests" / "fixtures" / "margin-synthetic-benchmark.pdf"
_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class BenchmarkCase(TypedDict):
    level: str
    question: str
    expected_facts: list[tuple[str, ...]]
    expected_pages: list[int]


@dataclass(frozen=True)
class BenchmarkOutcome:
    facts_matched: int
    facts_total: int
    facts_ok: bool
    cited_pages: list[int]
    page_ok: bool
    passed: bool


BENCHMARK_CASES: list[BenchmarkCase] = [
    {
        "level": "Level 1: Direct Fact Retrieval",
        "question": "In which cities did Arbor Dynamics launch the Canopy shuttle?",
        "expected_facts": [("meridian",), ("redwood harbor",)],
        "expected_pages": [1],
    },
    {
        "level": "Level 1: Direct Fact Retrieval",
        "question": "Which inference processor completed final design in April?",
        "expected_facts": [("fern-3",)],
        "expected_pages": [1],
    },
    {
        "level": "Level 2: Table Data Extraction",
        "question": "What was Q1 2026 mobility revenue and its year-over-year growth?",
        "expected_facts": [("1,092", "1.092"), ("30%", "30 percent")],
        "expected_pages": [2],
    },
    {
        "level": "Level 2: Table Data Extraction",
        "question": "How many days of field-unit inventory were reported for Q1 2026?",
        "expected_facts": [("22",)],
        "expected_pages": [2],
    },
    {
        "level": "Level 3: Multi-Hop Synthesis",
        "question": "Compare the Oregon and Arizona Canopy facilities by status and capacity.",
        "expected_facts": [
            ("oregon",),
            ("240,000",),
            ("equipment installation",),
            ("arizona",),
            ("600,000",),
            ("construction",),
        ],
        "expected_pages": [3],
    },
    {
        "level": "Level 3: Multi-Hop Synthesis",
        "question": "How does DappleGrid improve performance when part of a panel is shaded?",
        "expected_facts": [("24",), ("3x", "3 times", "three times"), ("shaded", "shade")],
        "expected_pages": [3],
    },
    {
        "level": "Level 4: Dense Technical Summarization",
        "question": "What architectural advances were introduced in Navigator 6.2?",
        "expected_facts": [
            ("reinforcement learning",),
            ("vision encoder",),
            ("compiler",),
            ("18%", "18 percent", "latency"),
        ],
        "expected_pages": [4],
    },
]


def cited_source_pages(answer: str, citations: Sequence[CitationReference]) -> list[int]:
    """Return unique page numbers for inline [1] and [1, 2] citations in answer."""
    by_source = {c.source_id: c.page for c in citations}
    pages: list[int] = []
    for group in _CITATION_GROUP.findall(answer):
        for raw in group.split(","):
            source_id = int(raw.strip())
            if source_id in by_source and by_source[source_id] not in pages:
                pages.append(by_source[source_id])
    return pages


def score_benchmark_case(
    case: BenchmarkCase, answer: str, citations: Sequence[CitationReference]
) -> BenchmarkOutcome:
    """Score fact recall and cited-page grounding for one benchmark answer."""
    answer_lower = answer.lower()
    facts_matched = sum(
        1
        for alt_group in case["expected_facts"]
        if any(alt.lower() in answer_lower or alt in answer for alt in alt_group)
    )
    facts_total = len(case["expected_facts"])
    facts_ok = facts_matched == facts_total
    cited_pages = cited_source_pages(answer, citations)
    page_ok = any(page in cited_pages for page in case["expected_pages"])
    return BenchmarkOutcome(
        facts_matched=facts_matched,
        facts_total=facts_total,
        facts_ok=facts_ok,
        cited_pages=cited_pages,
        page_ok=page_ok,
        passed=facts_ok and page_ok,
    )


async def _index_benchmark_pdf(pdf_path: Path) -> str:
    print(f"📄 Checking/Indexing document: {pdf_path.name}...")
    with pdf_path.open("rb") as f:
        upload = UploadFile(file=f, filename=pdf_path.name)
        doc_res = await process_document(upload)
    print(
        f"✅ Indexed {doc_res.pages_processed} pages, {doc_res.chunks} chunks "
        f"(Doc ID: {doc_res.document_id[:8]}...)\n"
    )
    return doc_res.document_id


def _print_case_result(
    idx: int, total: int, case: BenchmarkCase, answer: str, outcome: BenchmarkOutcome
) -> None:
    status = "✅ PASS" if outcome.passed else "❌ FAIL"
    print(f"[{idx}/{total}] {case['level']}")
    print(f"  Q: {case['question']}")
    print(f"  Result: {status}")
    print(f"  Answer: {answer[:120]}...")
    print(f"  Citations: {outcome.cited_pages} (Expected any of: {case['expected_pages']})")
    print(f"  Facts matched: {outcome.facts_matched}/{outcome.facts_total}")
    print("-" * 80)


async def run_evaluation() -> None:
    """Run the live RAG benchmark suite against the synthetic PDF fixture."""
    print("=" * 80)
    print("🚀 Starting Grounded RAG Benchmark Evaluation Suite")
    print("=" * 80)

    if not TEST_PDF.exists():
        print(f"❌ Error: Benchmark PDF not found at {TEST_PDF}")
        return

    document_id = await _index_benchmark_pdf(TEST_PDF)
    passed_count = 0
    total_count = len(BENCHMARK_CASES)

    for idx, case in enumerate(BENCHMARK_CASES, start=1):
        req = ChatRequest(question=case["question"], k=5, document_id=document_id)
        res = await chat(req)
        outcome = score_benchmark_case(case, res.answer, res.citations)
        if outcome.passed:
            passed_count += 1
        _print_case_result(idx, total_count, case, res.answer, outcome)

    score_pct = (passed_count / total_count) * 100
    print("\n" + "=" * 80)
    print(f"📊 Final Scorecard: {passed_count}/{total_count} Passed ({score_pct:.1f}% Accuracy)")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
