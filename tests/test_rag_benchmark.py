from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi import UploadFile

from eval_benchmark import cited_source_pages
from margin.models.schemas import ChatRequest
from margin.routes.chat import chat
from margin.services.ingestion import process_document

load_dotenv()

TEST_PDF_PATH = Path(__file__).parent / "fixtures" / "margin-synthetic-benchmark.pdf"


@pytest.fixture(scope="session", autouse=True)
def ensure_indexed():
    """Index the repository-owned synthetic benchmark before live tests."""
    import asyncio

    assert TEST_PDF_PATH.exists(), f"Benchmark PDF fixture missing at {TEST_PDF_PATH}"

    async def _index():
        with open(TEST_PDF_PATH, "rb") as stream:
            upload_file = UploadFile(file=stream, filename=TEST_PDF_PATH.name)
            response = await process_document(upload_file)
            return response.document_id

    return asyncio.run(_index())


async def ask(question: str, document_id: str):
    return await chat(ChatRequest(question=question, k=5, document_id=document_id))


def cited_pages(response):
    return cited_source_pages(response.answer, response.citations)


@pytest.mark.asyncio
async def test_level1_launch_cities(ensure_indexed):
    response = await ask(
        "In which cities did Arbor Dynamics launch the Canopy shuttle?", ensure_indexed
    )
    answer = response.answer.lower()
    assert "meridian" in answer
    assert "redwood harbor" in answer
    assert 1 in cited_pages(response)


@pytest.mark.asyncio
async def test_level1_inference_processor(ensure_indexed):
    response = await ask(
        "Which inference processor completed final design in April?", ensure_indexed
    )
    assert "fern-3" in response.answer.lower()
    assert 1 in cited_pages(response)


@pytest.mark.asyncio
async def test_level2_mobility_revenue(ensure_indexed):
    response = await ask(
        "What was Q1 2026 mobility revenue and its year-over-year growth?", ensure_indexed
    )
    answer = response.answer.lower()
    assert "1,092" in answer or "1.092" in answer
    assert "30%" in answer or "30 percent" in answer
    assert 2 in cited_pages(response)


@pytest.mark.asyncio
async def test_level2_inventory_days(ensure_indexed):
    response = await ask(
        "How many days of field-unit inventory were reported for Q1 2026?", ensure_indexed
    )
    assert "22" in response.answer
    assert 2 in cited_pages(response)


@pytest.mark.asyncio
async def test_level3_factory_programs(ensure_indexed):
    response = await ask(
        "Compare the Oregon and Arizona Canopy facilities by status and capacity.", ensure_indexed
    )
    answer = response.answer.lower()
    for expected in (
        "oregon",
        "240,000",
        "equipment installation",
        "arizona",
        "600,000",
        "construction",
    ):
        assert expected in answer
    assert 3 in cited_pages(response)


@pytest.mark.asyncio
async def test_level3_solar_power_zones(ensure_indexed):
    response = await ask(
        "How does DappleGrid improve performance when part of a panel is shaded?", ensure_indexed
    )
    answer = response.answer.lower()
    assert "24" in answer
    assert "three times" in answer or "3 times" in answer or "3x" in answer
    assert "shad" in answer
    assert 3 in cited_pages(response)


@pytest.mark.asyncio
async def test_level4_navigator_advances(ensure_indexed):
    response = await ask(
        "What architectural advances were introduced in Navigator 6.2?", ensure_indexed
    )
    answer = response.answer.lower()
    for alternatives in (
        ("dual-path vision encoder", "vision encoder"),
        ("reinforcement learning",),
        ("graph compiler", "compiler"),
        ("18%", "18 percent", "latency"),
    ):
        assert any(term in answer for term in alternatives)
    assert 4 in cited_pages(response)
