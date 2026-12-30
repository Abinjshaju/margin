from __future__ import annotations

from eval_benchmark import BenchmarkCase, cited_source_pages, score_benchmark_case
from margin.services.records import CitationReference


def _citation(source_id: int, page: int) -> CitationReference:
    return CitationReference(
        source_id=source_id,
        document="bench.pdf",
        document_id="doc-1",
        page=page,
        chunk_id=0,
        snippet="snippet",
    )


def test_cited_source_pages_resolves_only_actually_cited_sources() -> None:
    citations = [_citation(1, 1), _citation(2, 4), _citation(3, 2)]
    assert cited_source_pages("Fact [2] and [1] and [2] and [99].", citations) == [4, 1]
    assert cited_source_pages("Combined fact [1, 3] and [2, 99].", citations) == [1, 2, 4]
    assert cited_source_pages("Fact with no inline citation.", citations) == []


def test_score_benchmark_case_rejects_missing_or_wrong_citations() -> None:
    case: BenchmarkCase = {
        "level": "Level 1",
        "question": "Where?",
        "expected_facts": [("meridian",)],
        "expected_pages": [1],
    }
    citations = [_citation(1, 1), _citation(2, 4)]

    passed = score_benchmark_case(case, "Meridian [1].", citations)
    assert passed.passed is True
    assert passed.cited_pages == [1]

    missing_cite = score_benchmark_case(case, "Meridian.", citations)
    assert missing_cite.facts_ok is True
    assert missing_cite.page_ok is False
    assert missing_cite.passed is False

    wrong_cite = score_benchmark_case(case, "Meridian [2].", citations)
    assert wrong_cite.facts_ok is True
    assert wrong_cite.page_ok is False
    assert wrong_cite.passed is False

    out_of_range = score_benchmark_case(case, "Meridian [99].", citations)
    assert out_of_range.page_ok is False
    assert out_of_range.passed is False
