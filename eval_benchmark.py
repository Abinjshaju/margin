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
from pathlib import Path

from dotenv import load_dotenv
from fastapi import UploadFile

from margin.models.schemas import ChatRequest
from margin.routes.chat import chat
from margin.services.ingestion import process_document

load_dotenv()

TEST_PDF = Path(__file__).parent / "tests" / "fixtures" / "margin-synthetic-benchmark.pdf"

BENCHMARK_CASES = [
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
        "expected_facts": [("oregon",
            ),
            ("240,000",
            ),
            ("equipment installation",
            ),
            ("arizona",
            ),
            ("600,000",
            ),
            ("construction",
            )],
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
        "expected_facts": [("reinforcement learning",
            ),
            ("vision encoder",
            ),
            ("compiler",
            ),
            ("18%",
            "18 percent",
            "latency")],
        "expected_pages": [4],
    },
]


async def run_evaluation():
    print("=" * 80)
    print("🚀 Starting Grounded RAG Benchmark Evaluation Suite")
    print("=" * 80)

    if not TEST_PDF.exists():
        print(f"❌ Error: Benchmark PDF not found at {TEST_PDF}")
        return

    print(f"📄 Checking/Indexing document: {TEST_PDF.name}...")
    with open(TEST_PDF, "rb") as f:
        upload = UploadFile(file=f, filename=TEST_PDF.name)
        doc_res = await process_document(upload)
        print(
            f"✅ Indexed {doc_res.pages_processed} pages, {doc_res.chunks} chunks "
            f"(Doc ID: {doc_res.document_id[:8]}...)\n"
        )

    passed_count = 0
    total_count = len(BENCHMARK_CASES)

    for idx, case in enumerate(BENCHMARK_CASES, start=1):
        print(f"[{idx}/{total_count}] {case['level']}")
        print(f"  Q: {case['question']}")

        req = ChatRequest(
            question=case["question"],
            k=5,
            document_id=doc_res.document_id,
        )
        res = await chat(req)
        answer_lower = res.answer.lower()

        # Check fact recall with alternative synonyms/formats
        facts_found = []
        for alt_group in case["expected_facts"]:
            if any(alt.lower() in answer_lower or alt in res.answer for alt in alt_group):
                facts_found.append(alt_group[0])
        facts_ok = len(facts_found) == len(case["expected_facts"])

        # Check page grounding
        cited_pages = [c.page for c in res.citations]
        page_ok = any(p in cited_pages for p in case["expected_pages"])

        is_passed = facts_ok and page_ok
        if is_passed:
            passed_count += 1
            status = "✅ PASS"
        else:
            status = "❌ FAIL"

        print(f"  Result: {status}")
        print(f"  Answer: {res.answer[:120]}...")
        print(f"  Citations: {cited_pages} (Expected any of: {case['expected_pages']})")
        print(f"  Facts matched: {len(facts_found)}/{len(case['expected_facts'])}")
        print("-" * 80)

    score_pct = (passed_count / total_count) * 100
    print("\n" + "=" * 80)
    print(f"📊 Final Scorecard: {passed_count}/{total_count} Passed ({score_pct:.1f}% Accuracy)")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
