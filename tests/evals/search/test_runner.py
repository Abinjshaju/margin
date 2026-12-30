import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from evals.budget import PaidProviderRefused, check_budget
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.results import RunLog, summarize
from evals.search import embed_cache, indexing
from evals.search.embed_cache import EmbeddingCache, ModelUnavailable
from evals.search.remembering import EVAL_SCOPE, RememberingIndex
from evals.search.scoring import score_question
from evals.search.smoke import run_smoke
from evals.setups import SETUPS
from margin.services.providers import ModelEndpoint
from margin.services.records import Candidate
from margin.services.search import SearchResult, reranking, search


def candidate(doc: str, chunk: int = 0) -> Candidate:
    return {
        "document_id": doc,
        "version_id": doc,
        "source_url": None,
        "chunk_id": chunk,
        "document": doc,
        "page": 1,
        "text": doc,
        "score": 0.8,
    }


@pytest.mark.parametrize("url", [None, "https://paid.example/v1", "https://localhost.bad/v1"])
def test_budget_refuses_paid_hosts_without_exposing_keys(url) -> None:
    with pytest.raises(PaidProviderRefused) as error:
        check_budget(ModelEndpoint(url, "never-print-this-key", "model"), 0)
    assert "never-print-this-key" not in str(error.value)
    assert ("api.openai.com" if url is None else url.split("/")[2]) in str(error.value)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]", "api.groq.com"])
def test_budget_allows_exact_free_hosts(host) -> None:
    check_budget(ModelEndpoint(f"http://{host}/v1", "test-key", "model"), 0)


def test_budget_guard_runs_before_an_embedding_request(tmp_path, monkeypatch) -> None:
    calls = AsyncMock(side_effect=AssertionError("Paid model must not be called"))
    monkeypatch.setattr(embed_cache, "embed_texts", calls)
    endpoint = ModelEndpoint("https://paid.example/v1", "test-key", "model")
    with EmbeddingCache(tmp_path / "cache.sqlite3") as cache, pytest.raises(PaidProviderRefused):
        asyncio.run(cache.embed(["text"], "document", endpoint, 0))
    calls.assert_not_awaited()


def test_embedding_cache_commits_batches_and_resumes_without_repeating_calls(
    tmp_path, monkeypatch
) -> None:
    endpoint = ModelEndpoint("http://localhost/v1", "ollama", "nomic-embed-text")
    calls = AsyncMock(side_effect=[[[0.25]], RuntimeError("interrupted")])
    monkeypatch.setattr(embed_cache, "embed_texts", calls)
    path = tmp_path / "embeddings.sqlite3"
    with EmbeddingCache(path) as cache, pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(cache.embed(["one", "two"], "document", endpoint, 0, batch_size=1))
    calls = AsyncMock(return_value=[[0.5]])
    monkeypatch.setattr(embed_cache, "embed_texts", calls)
    with EmbeddingCache(path) as cache:
        assert asyncio.run(cache.embed(["one", "two"], "document", endpoint, 0)) == [[0.25], [0.5]]
        calls.assert_awaited_once_with(["two"], kind="document", endpoint=endpoint)
        calls.reset_mock()
        assert asyncio.run(cache.embed(["one", "two"], "document", endpoint, 0)) == [[0.25], [0.5]]
        calls.assert_not_awaited()
        asyncio.run(cache.embed(["one"], "query", endpoint, 0))
        calls.assert_awaited_once_with(["one"], kind="query", endpoint=endpoint)
        calls.reset_mock()
        asyncio.run(cache.embed(["one"], "document", replace(endpoint, model="other"), 0))
        calls.assert_awaited_once_with(
            ["one"], kind="document", endpoint=replace(endpoint, model="other")
        )


def test_embedding_service_failure_retries_three_times_and_can_resume(
    tmp_path, monkeypatch
) -> None:
    import httpx
    import openai._base_client as sdk
    from openai import AsyncOpenAI

    from margin.services import providers

    calls = Mock(side_effect=httpx.ConnectError("offline mock transport"))
    waits = AsyncMock()
    monkeypatch.setattr(sdk.anyio, "sleep", waits)
    endpoint = ModelEndpoint("http://localhost/v1", "ollama", "model")
    monkeypatch.setattr(providers, "resolve_endpoint", lambda job: endpoint)

    async def request() -> None:
        async with AsyncOpenAI(
            api_key="ollama",
            base_url=endpoint.base_url,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(calls)),
        ) as client:
            assert client.max_retries == 2
            monkeypatch.setattr(providers, "get_client", lambda endpoint: client)
            with EmbeddingCache(tmp_path / "cache.sqlite3") as cache:
                await cache.embed(["text"], "document", endpoint, 0)

    with pytest.raises(ModelUnavailable, match="resum"):
        asyncio.run(request())
    assert calls.call_count == 3
    delays = [call.args[0] for call in waits.await_args_list]
    assert len(delays) == 2 and 0 < delays[0] < delays[1] < 2


def test_remembered_candidates_match_independent_setups_and_are_not_mutated(monkeypatch) -> None:
    dense = [candidate("a"), candidate("b"), candidate("a", 1)]
    sparse = [candidate("b"), candidate("c")]
    base = SimpleNamespace(
        has_passages=AsyncMock(return_value=True),
        dense_search=AsyncMock(return_value=dense),
        keyword_search=AsyncMock(return_value=sparse),
    )
    ranker = SimpleNamespace(
        rerank=lambda request: [{**row, "score": 0.9} for row in request.passages]
    )
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: ranker)
    remembered = RememberingIndex(base)
    remembered.begin_question()
    for config in SETUPS.values():
        expected = asyncio.run(search("question", 25, EVAL_SCOPE, config, base, [0.1]))
        actual = asyncio.run(search("question", 25, EVAL_SCOPE, config, remembered, [0.1]))
        assert actual.items == expected.items and actual.reranked == expected.reranked
    base.dense_search.reset_mock()
    base.keyword_search.reset_mock()
    remembered.begin_question()
    for config in SETUPS.values():
        asyncio.run(search("next", 25, EVAL_SCOPE, config, remembered, [0.1]))
    assert base.dense_search.call_count == base.keyword_search.call_count == 1
    rows = asyncio.run(remembered.dense_search(EVAL_SCOPE, [0.1], 3))
    rows[0]["text"] = "changed"
    assert asyncio.run(remembered.dense_search(EVAL_SCOPE, [0.1], 3))[0]["text"] == "a"


def test_document_scoring_collapses_chunks_at_best_rank() -> None:
    from evals.records import Question

    question = Question("q", "basic", "question", ("b",), "", ())
    result = SearchResult([candidate("a"), candidate("a", 1), candidate("b")], None, {})
    row = score_question(question, "dense", result)
    assert row["distinct_documents"] == 2
    assert row["metrics"]["mrr@10"] == 0.5
    assert row["metrics"]["recall@5"] == row["metrics"]["recall@25"] == 1.0


def test_passage_recall_at_5_and_passage_document_ids_preserve_raw_repeats() -> None:
    from evals.records import Question

    question = Question("q", "basic", "question", ("b",), "", ())
    items = [candidate("a", i) for i in range(5)] + [candidate("b", 0)]
    row = score_question(question, "dense", SearchResult(items, None, {}))

    assert row["passage_document_ids"] == ["a", "a", "a", "a", "a", "b"]
    assert row["metrics"]["recall@5"] == 1.0
    assert row["metrics"]["passage_recall@5"] == 0.0


def test_invalid_reranking_marks_log_and_summary_refuses_it(tmp_path) -> None:
    from evals.records import Question

    log = RunLog(tmp_path / "raw.jsonl", {"commit": "test"})
    question = Question("q", "basic", "question", ("b",), "", ())
    with pytest.raises(InvalidRun):
        try:
            score_question(
                question, "hybrid-rerank", SearchResult([candidate("a"), candidate("b")], False, {})
            )
        except InvalidRun:
            log.invalidate("reranker failure")
            raise
    assert log.status == "invalid"
    with pytest.raises(InvalidRun):
        summarize(log, {}, {}, 0)


def test_run_log_resumes_finished_rows_and_truncates_a_torn_last_line(tmp_path) -> None:
    path = tmp_path / "raw.jsonl"
    identity = {"commit": "test", "settings": {"candidate_k": 25}}
    log = RunLog(path, identity)
    log.append(
        {
            "kind": "question",
            "question_id": "q",
            "setup": "dense",
            "type": "basic",
            "metrics": {"recall@5": 1.0},
            "distinct_documents": 1,
            "reranked": None,
        }
    )
    with path.open("ab") as stream:
        stream.write(b'{"kind": "question"')
    resumed = RunLog(path, identity)
    assert ("q", "dense") in resumed.finished
    resumed.append({"kind": "status", "status": "running"})
    assert all(json.loads(line) for line in path.read_text().splitlines())
    with pytest.raises(ValueError, match="fingerprint"):
        RunLog(path, {**identity, "commit": "different"})


def test_half_built_index_rebuilds_from_cache_and_obeys_add_limit(tmp_path, monkeypatch) -> None:
    from evals.records import Document

    collection = Mock()
    collection.count.return_value = 2
    client = Mock()
    client.list_collections.return_value = [SimpleNamespace(name="evaluation_chunks")]
    client.get_or_create_collection.return_value = collection
    client.get_max_batch_size.return_value = 1
    monkeypatch.setattr(indexing, "PersistentClient", Mock(return_value=client))
    docs = [Document("a", "wiki", "Title A", "one"), Document("b", "wiki", "Title B", "two")]
    calls = AsyncMock(return_value=[[0.5]])
    monkeypatch.setattr(embed_cache, "embed_texts", calls)
    endpoint = ModelEndpoint("http://localhost", "ollama", "nomic-embed-text")
    counter = Mock(return_value=2049)
    with EmbeddingCache(tmp_path / "vectors.sqlite3") as cache:
        first = asyncio.run(
            indexing.build_index(
                docs,
                indexing.IndexBuild(
                    RunOptions(data_dir=tmp_path), endpoint, cache, {"sample": "one"}, counter
                ),
            )
        )
        assert first.chunk_count == first.over_limit_chunks == 2
        assert collection.add.call_count == 2
        assert [call.args[0] for call in counter.call_args_list] == [
            "search_document: one",
            "search_document: two",
        ]
        metadata = collection.add.call_args_list[0].kwargs["metadatas"]
        assert metadata == [{"document_id": "a", "filename": "Title A", "page": 1, "chunk_id": 0}]
        first.marker.unlink()
        calls.reset_mock()
        asyncio.run(
            indexing.build_index(
                docs,
                indexing.IndexBuild(
                    RunOptions(data_dir=tmp_path),
                    endpoint,
                    cache,
                    {"sample": "one"},
                    lambda text: 2049,
                ),
            )
        )
        calls.assert_not_awaited()
        assert client.delete_collection.call_count == 2
        assert first.marker.exists()


def test_smoke_is_offline_complete_and_has_portable_provenance() -> None:
    summary = run_smoke()
    assert summary["status"] == "complete"
    assert set(summary["setups"]) == set(SETUPS)
    assert summary["question_count"] == 5 and summary["skipped_count"] == 1
    for result in summary["setups"].values():
        assert result["means"]["recall@5"] == result["means"]["mrr@10"] == 1.0
    provenance = summary["provenance"]
    assert {
        "commit",
        "settings",
        "dataset_revision",
        "sample_hash",
        "models",
        "machine",
        "libraries",
    } <= provenance.keys()
    assert "hostname" not in json.dumps(summary).lower()
    assert str(Path.cwd()) not in json.dumps(summary)
    assert summary["speed"]["question_count"] == 6


@pytest.mark.parametrize(
    "detail", ["OPENAI_API_KEY is not set", "MARGIN_EMBEDDING_API_KEY is not set"]
)
def test_cli_prints_missing_key_detail_without_a_traceback(monkeypatch, capsys, detail) -> None:
    import sys

    from fastapi import HTTPException

    from evals import __main__
    from evals.search import runner

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals",
            "run",
            "--split",
            "tuning",
            "--variant",
            "test",
            "--chunking",
            "tokens-384",
            "--tokenizer",
            "normalized",
        ],
    )
    run = Mock(side_effect=HTTPException(status_code=500, detail=detail))
    monkeypatch.setattr(runner, "run", run)
    with pytest.raises(SystemExit) as stopped:
        __main__.main()
    assert stopped.value.code == 1
    assert capsys.readouterr().err == f"Evaluation stopped: {detail}\n"
    assert run.call_args.args[0].chunking == "tokens-384"
    assert isinstance(run.call_args.args[0], RunOptions)
    assert run.call_args.args[0].tokenizer == "normalized"
