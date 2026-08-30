#!/usr/bin/env python3
"""
RAG Accuracy & Retrieval Evaluation Suite

Evaluates 4 levels of retrieval and generation accuracy on the Tesla Q1 document:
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

TEST_PDF = Path(__file__).parent / "data" / "sample_documents" / "TSLA-Q1-2026-Update.pdf"

BENCHMARK_CASES = [
    {
        "level": "Level 1: Direct Fact Retrieval",
        "question": "In which cities did Tesla officially launch unsupervised Robotaxi rides in April 2026?",
        "expected_facts": [("dallas",), ("houston",)],
        "expected_pages": [9, 3],
    },
    {
        "level": "Level 1: Direct Fact Retrieval",
        "question": "What specific model of inference processor completed its final chip design in April?",
        "expected_facts": [("ai5",)],
        "expected_pages": [8, 7],
    },
    {
        "level": "Level 2: Table Data Extraction",
        "question": "What was Tesla's total automotive revenue for Q1 2026, and what was the year-over-year percentage increase?",
        "expected_facts": [("16,234", "16.234"), ("16%", "16 percent")],
        "expected_pages": [4, 3, 5],
    },
    {
        "level": "Level 2: Table Data Extraction",
        "question": "How many days of supply did Tesla have for its global vehicle inventory in Q1 2026?",
        "expected_facts": [("27",)],
        "expected_pages": [5, 6],
    },
    {
        "level": "Level 3: Multi-Hop Synthesis",
        "question": "What are the planned production capacities and statuses for the Optimus lines being built in California and Texas?",
        "expected_facts": [("california",), ("1 million", "1,000,000", "1m"), ("texas",), ("10 million", "10,000,000", "10m"), ("construction",)],
        "expected_pages": [6],
    },
    {
        "level": "Level 3: Multi-Hop Synthesis",
        "question": "How does the new solar panel produced at Gigafactory New York improve performance in shady conditions?",
        "expected_facts": [("18",), ("3x", "3 times", "three times"), ("shady", "shade")],
        "expected_pages": [6],
    },
    {
        "level": "Level 4: Dense Technical Summarization",
        "question": "What specific architectural advances were introduced in the FSD (Supervised) v14.3 update?",
        "expected_facts": [("reinforcement learning", "rl"), ("vision encoder", "neural network"), ("compiler",), ("20%", "latency")],
        "expected_pages": [8, 9],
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
        print(f"✅ Indexed {doc_res.pages_processed} pages, {doc_res.chunks} chunks (Doc ID: {doc_res.document_id[:8]}...)\n")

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
