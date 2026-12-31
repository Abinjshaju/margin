from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import load_dotenv

from eval_benchmark import cited_source_pages
from evals.live import LiveAnswer, LiveMargin

load_dotenv()

TEST_PDF_PATH = Path(__file__).parent / "fixtures" / "margin-synthetic-benchmark.pdf"


@pytest.fixture(scope="session")
def margin() -> Iterator[LiveMargin]:
    with LiveMargin.from_env() as client:
        yield client


@pytest.fixture(scope="session")
def document_id(margin: LiveMargin) -> str:
    """Import the repository-owned synthetic benchmark before asking about it."""
    return margin.upload(TEST_PDF_PATH)


def cited_pages(response: LiveAnswer) -> list[int]:
    return cited_source_pages(response.answer, response.citations)


def test_level1_launch_cities(margin, document_id):
    response = margin.ask(
        "In which cities did Arbor Dynamics launch the Canopy shuttle?", document_id
    )
    answer = response.answer.lower()
    assert "meridian" in answer
    assert "redwood harbor" in answer
    assert 1 in cited_pages(response)


def test_level1_inference_processor(margin, document_id):
    response = margin.ask("Which inference processor completed final design in April?", document_id)
    assert "fern-3" in response.answer.lower()
    assert 1 in cited_pages(response)


def test_level2_mobility_revenue(margin, document_id):
    response = margin.ask(
        "What was Q1 2026 mobility revenue and its year-over-year growth?", document_id
    )
    answer = response.answer.lower()
    assert "1,092" in answer or "1.092" in answer
    assert "30%" in answer or "30 percent" in answer
    assert 2 in cited_pages(response)


def test_level2_inventory_days(margin, document_id):
    response = margin.ask(
        "How many days of field-unit inventory were reported for Q1 2026?", document_id
    )
    assert "22" in response.answer
    assert 2 in cited_pages(response)


def test_level3_factory_programs(margin, document_id):
    response = margin.ask(
        "Compare the Oregon and Arizona Canopy facilities by status and capacity.", document_id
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


def test_level3_solar_power_zones(margin, document_id):
    response = margin.ask(
        "How does DappleGrid improve performance when part of a panel is shaded?", document_id
    )
    answer = response.answer.lower()
    assert "24" in answer
    assert "three times" in answer or "3 times" in answer or "3x" in answer
    assert "shad" in answer
    assert 3 in cited_pages(response)


def test_level4_navigator_advances(margin, document_id):
    response = margin.ask(
        "What architectural advances were introduced in Navigator 6.2?", document_id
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
