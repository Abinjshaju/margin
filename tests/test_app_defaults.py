from __future__ import annotations

from margin.services.search.config import RetrievalConfig


def test_app_default_matches_baseline_config() -> None:
    app_default = RetrievalConfig.app_default()
    baseline = RetrievalConfig.baseline()

    assert (app_default.chunking, app_default.tokenizer) == (baseline.chunking, baseline.tokenizer)
    assert (app_default.chunking, app_default.tokenizer) == ("chars-4000", "whitespace")
    assert (app_default.expand, app_default.steps) == (True, True)
    assert (baseline.expand, baseline.steps) == (False, False)
    assert (
        app_default.keyword,
        app_default.dense,
        app_default.rerank,
        app_default.candidate_k,
    ) == (True, True, True, 25)
