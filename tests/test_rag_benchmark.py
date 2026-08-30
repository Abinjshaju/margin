from pathlib import Path
import pytest
from dotenv import load_dotenv
from fastapi import UploadFile

from margin.models.schemas import ChatRequest
from margin.routes.chat import chat
from margin.services.ingestion import process_document

load_dotenv()

TEST_PDF_PATH = Path(__file__).parent / "fixtures" / "TSLA-Q1-2026-Update.pdf"


@pytest.fixture(scope="session", autouse=True)
def ensure_indexed():
    """Ensure the benchmark PDF is indexed in the Chroma collection before tests run."""
    import asyncio
    assert TEST_PDF_PATH.exists(), f"Benchmark PDF fixture missing at {TEST_PDF_PATH}"

    async def _index():
        with open(TEST_PDF_PATH, "rb") as f:
            upload_file = UploadFile(file=f, filename=TEST_PDF_PATH.name)
            res = await process_document(upload_file)
            return res.document_id

    doc_id = asyncio.run(_index())
    return doc_id



@pytest.mark.asyncio
async def test_level1_robotaxi_launch_cities(ensure_indexed):
    """Level 1: Direct Fact Retrieval - Robotaxi cities."""
    req = ChatRequest(
        question="In which cities did Tesla officially launch unsupervised Robotaxi rides in April 2026?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer.lower()
    
    assert "dallas" in answer, "Expected 'Dallas' in answer"
    assert "houston" in answer, "Expected 'Houston' in answer"
    assert len(res.citations) > 0, "Expected at least one citation"
    
    pages = [c.page for c in res.citations]
    assert 9 in pages or 3 in pages, f"Expected page 9 or 3 in citations, got {pages}"


@pytest.mark.asyncio
async def test_level1_ai5_inference_processor(ensure_indexed):
    """Level 1: Direct Fact Retrieval - Next-gen processor chip design."""
    req = ChatRequest(
        question="What specific model of inference processor completed its final chip design in April?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer.lower()
    
    assert "ai5" in answer, "Expected 'AI5' in answer"
    assert len(res.citations) > 0, "Expected citations"
    pages = [c.page for c in res.citations]
    assert 8 in pages or 7 in pages, f"Expected page 8 or 7 in citations, got {pages}"


@pytest.mark.asyncio
async def test_level2_total_automotive_revenue(ensure_indexed):
    """Level 2: Table Data Extraction - Automotive revenue & YoY growth."""
    req = ChatRequest(
        question="What was Tesla's total automotive revenue for Q1 2026, and what was the year-over-year percentage increase?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer
    
    assert "16,234" in answer or "16.234" in answer, "Expected $16,234M in answer"
    assert "16%" in answer or "16 percent" in answer.lower(), "Expected 16% YoY increase"
    assert len(res.citations) > 0, "Expected citations"
    pages = [c.page for c in res.citations]
    assert 4 in pages or 3 in pages or 5 in pages, f"Expected financial table page in citations, got {pages}"


@pytest.mark.asyncio
async def test_level2_days_of_supply_inventory(ensure_indexed):
    """Level 2: Table Data Extraction - Global vehicle inventory days of supply."""
    req = ChatRequest(
        question="How many days of supply did Tesla have for its global vehicle inventory in Q1 2026?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer
    
    assert "27" in answer, "Expected '27 days' in answer"
    assert len(res.citations) > 0, "Expected citations"
    pages = [c.page for c in res.citations]
    assert 5 in pages or 6 in pages, f"Expected page 5 or 6 in citations, got {pages}"


@pytest.mark.asyncio
async def test_level3_optimus_production_capacities(ensure_indexed):
    """Level 3: Multi-Hop Synthesis - Optimus factory capacities and statuses."""
    req = ChatRequest(
        question="What are the planned production capacities and statuses for the Optimus lines being built in California and Texas?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer.lower()
    
    assert "california" in answer, "Expected California in answer"
    assert "1 million" in answer or "1,000,000" in answer or "1m" in answer, "Expected 1M robot capacity for CA"
    assert "texas" in answer, "Expected Texas in answer"
    assert "10 million" in answer or "10,000,000" in answer or "10m" in answer, "Expected 10M robot capacity for TX"
    assert "construction" in answer, "Expected construction status in answer"
    
    pages = [c.page for c in res.citations]
    assert 6 in pages, f"Expected page 6 in citations, got {pages}"


@pytest.mark.asyncio
async def test_level3_solar_panel_power_zones(ensure_indexed):
    """Level 3: Multi-Hop Synthesis - Gigafactory NY solar panel power zones."""
    req = ChatRequest(
        question="How does the new solar panel produced at Gigafactory New York improve performance in shady conditions?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer.lower()
    
    assert "18" in answer, "Expected 18 individual power zones"
    assert "3x" in answer or "3 times" in answer or "three times" in answer, "Expected 3x conventional panel"
    assert "shad" in answer, "Expected shady/shade in answer"
    
    pages = [c.page for c in res.citations]
    assert 6 in pages, f"Expected page 6 in citations, got {pages}"


@pytest.mark.asyncio
async def test_level4_fsd_v14_3_advances(ensure_indexed):
    """Level 4: Dense Technical Summarization - FSD v14.3 architectural advances."""
    req = ChatRequest(
        question="What specific architectural advances were introduced in the FSD (Supervised) v14.3 update?",
        k=5,
        document_id=ensure_indexed,
    )
    res = await chat(req)
    answer = res.answer.lower()
    
    assert "reinforcement learning" in answer or "rl" in answer, "Expected Reinforcement Learning mention"
    assert "vision encoder" in answer or "encoder" in answer or "neural network" in answer, "Expected vision encoder mention"
    assert "compiler" in answer, "Expected AI compiler rewrite mention"
    assert "20%" in answer or "latency" in answer, "Expected 20% latency reduction mention"
    
    pages = [c.page for c in res.citations]
    assert 8 in pages or 9 in pages, f"Expected page 8 or 9 in citations, got {pages}"

