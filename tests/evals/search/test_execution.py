import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from evals import provenance, results
from evals.dataset.manifest import ids_hash
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.records import Document, Question
from evals.results import RunLog
from evals.search import embed_cache, execution, indexing, preparation, runner
from evals.search.embed_cache import EmbeddingCache
from evals.search.indexing import BuiltIndex
from evals.search.smoke import FakeRanker
from evals.setups import SETUPS
from margin.services.providers import ModelEndpoint
from margin.services.search import pipeline, reranking


@pytest.fixture
def offline_run(tmp_path, monkeypatch):
    documents = [
        Document("a", "wiki", "Amber title", "amber project"),
        Document("b", "wiki", "Birch title", "birch project"),
    ]
    questions = [
        Question("q-a", "basic", "amber", ("a",), "", ()),
        Question("q-b", "basic", "birch", ("b",), "", ()),
        Question("q-skip", "info_not_found", "absent", (), "", ()),
    ]
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        "\n".join(
            json.dumps({"id": doc.id, "source": doc.source, "title": doc.title, "text": doc.text})
            for doc in documents
        )
        + "\n"
    )
    description = SimpleNamespace(
        revision="test-revision",
        sample_size=2,
        sample_ids_sha256=ids_hash(["a", "b"]),
        source_counts={"wiki": 2},
    )
    monkeypatch.setattr(preparation, "load_manifest", lambda: description)
    monkeypatch.setattr(runner, "load_manifest", lambda: description)
    monkeypatch.setattr(runner, "load_questions", lambda *args: questions)
    monkeypatch.setattr(runner, "require_clean_checkout", lambda: "test-commit")
    endpoint = ModelEndpoint("http://localhost/v1", "ollama", "fixed-vectors")
    monkeypatch.setattr(runner, "resolve_endpoint", lambda job: endpoint)
    monkeypatch.setattr(preparation, "token_counter", lambda: lambda text: 10)
    monkeypatch.setattr(
        provenance, "machine_info", lambda: {"chip": "test-chip", "memory_bytes": 1024}
    )
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "published")
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: FakeRanker())

    async def embed(texts, kind, endpoint=None):
        del kind, endpoint
        return [[1.0, 0.0] if "amber" in text else [0.0, 1.0] for text in texts]

    cached = AsyncMock(side_effect=embed)
    live = AsyncMock(side_effect=embed)
    monkeypatch.setattr(embed_cache, "embed_texts", cached)
    monkeypatch.setattr(pipeline, "embed_texts", live)
    return tmp_path, cached, live


def test_complete_real_path_records_provenance_and_resumes_without_model_calls(offline_run) -> None:
    directory, cached, live = offline_run
    path = runner.run(
        RunOptions(setups=tuple(SETUPS), split="tuning", variant="test", data_dir=directory)
    )
    summary = json.loads(path.read_text())
    assert path.parent == results.RESULTS_DIR
    assert summary["status"] == "complete" and summary["skipped_count"] == 1
    assert summary["question_count"] == 2
    assert summary["provenance"]["commit"] == "test-commit"
    assert summary["provenance"]["dataset_revision"] == "test-revision"
    assert summary["provenance"]["models"]["embedding"] == "fixed-vectors"
    assert summary["provenance"]["machine"]["chip"] == "test-chip"
    assert summary["speed"]["cached"] is False and summary["speed"]["question_count"] == 3
    assert live.await_count == 4  # one warm-up plus three fresh query embeddings
    for setup in summary["setups"].values():
        assert setup["question_count"] == setup["by_type"]["basic"]["question_count"] == 2
    encoded = json.dumps(summary)
    assert str(directory) not in encoded and "ollama" not in encoded
    assert "hostname" not in encoded and "username" not in encoded
    original = path.read_bytes()
    cached.reset_mock()
    live.reset_mock()
    assert (
        runner.run(
            RunOptions(setups=tuple(SETUPS), split="tuning", variant="test", data_dir=directory)
        ).read_bytes()
        == original
    )
    cached.assert_not_awaited()
    live.assert_not_awaited()


def test_interrupted_quality_resumes_cached_embeddings_and_finished_rows(offline_run) -> None:
    directory, cached, live = offline_run
    original = cached.side_effect

    async def interrupt(texts, kind, endpoint=None):
        if texts == ["birch"] and kind == "query":
            raise RuntimeError("interrupted")
        return await original(texts, kind, endpoint=endpoint)

    cached.side_effect = interrupt
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run(
            RunOptions(setups=tuple(SETUPS), split="tuning", variant="resume", data_dir=directory)
        )
    assert not results.RESULTS_DIR.exists()
    cached.side_effect = original
    cached.reset_mock()
    result = runner.run(
        RunOptions(setups=tuple(SETUPS), split="tuning", variant="resume", data_dir=directory)
    )
    assert json.loads(result.read_text())["question_count"] == 2
    cached.assert_awaited_once_with(
        ["birch"],
        kind="query",
        endpoint=ModelEndpoint("http://localhost/v1", "ollama", "fixed-vectors"),
    )
    rows = [
        json.loads(line)
        for line in (directory / "runs/resume-tuning.jsonl").read_text().splitlines()
    ]
    finished = [(row["question_id"], row["setup"]) for row in rows if row["kind"] == "question"]
    assert len(finished) == len(set(finished)) == 8


def test_partial_run_never_writes_a_committed_summary(offline_run) -> None:
    directory, _, _ = offline_run
    path = runner.run(
        RunOptions(
            setups=("dense",),
            split="tuning",
            variant="limited",
            data_dir=directory,
            limit_documents=1,
            limit_questions=1,
        )
    )
    assert path.parent == directory / "runs"
    summary = json.loads(path.read_text())
    assert summary["status"] == "partial"
    assert summary["provenance"]["settings"]["partial"] is True
    assert not results.RESULTS_DIR.exists()
    with pytest.raises(ValueError, match="Partial"):
        results.write_summary(results.RESULTS_DIR / "forbidden.json", summary)


def test_reranker_failure_invalidates_whole_run_and_writes_no_summary(
    offline_run, monkeypatch
) -> None:
    directory, _, _ = offline_run
    monkeypatch.setattr(
        reranking, "get_flashrank_ranker", Mock(side_effect=RuntimeError("unavailable"))
    )
    with pytest.raises(InvalidRun):
        runner.run(
            RunOptions(setups=tuple(SETUPS), split="tuning", variant="invalid", data_dir=directory)
        )
    assert not results.RESULTS_DIR.exists()
    rows = [
        json.loads(line)
        for line in (directory / "runs/invalid-tuning.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["status"] == "invalid"


def test_dirty_checkout_is_refused_before_resolving_a_provider(tmp_path, monkeypatch) -> None:
    dirty = Mock(return_value=SimpleNamespace(returncode=1))
    monkeypatch.setattr(provenance.subprocess, "run", dirty)
    endpoint = Mock(side_effect=AssertionError("Provider must not resolve"))
    monkeypatch.setattr(runner, "resolve_endpoint", endpoint)
    with pytest.raises(ValueError, match="uncommitted"):
        runner.run(
            RunOptions(setups=("dense",), split="tuning", variant="dirty", data_dir=tmp_path)
        )
    endpoint.assert_not_called()


def test_speed_pass_runs_first_30_questions_without_candidate_or_embedding_cache(
    tmp_path, monkeypatch
) -> None:
    items = [
        {
            "document_id": doc,
            "version_id": doc,
            "source_url": None,
            "document": doc,
            "text": doc,
            "page": 1,
            "chunk_id": 0,
            "score": 0.9,
        }
        for doc in ("a", "b")
    ]
    index = SimpleNamespace(
        has_passages=AsyncMock(return_value=True),
        dense_search=AsyncMock(return_value=items),
        keyword_search=AsyncMock(return_value=[]),
    )
    built = BuiltIndex(index, 2, 0, tmp_path / "complete.json")
    questions = [Question(f"q{i}", "unscorable", f"question{i}", (), "", ()) for i in range(35)]
    live = AsyncMock(return_value=[[0.1]])
    monkeypatch.setattr(pipeline, "embed_texts", live)
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: FakeRanker())
    with EmbeddingCache(tmp_path / "cache.sqlite3") as cache:
        log = RunLog(tmp_path / "speed.jsonl", {"commit": "test"})
        context = execution.Execution(
            built,
            questions,
            RunOptions(setups=("dense",)),
            ModelEndpoint("http://localhost", "ollama", "fixed"),
            cache,
            log,
        )
        summary = asyncio.run(execution.execute(context))
    assert (
        live.await_count == index.dense_search.call_count == index.keyword_search.call_count == 31
    )
    assert live.await_args_list[0].args == (["question0"],)
    assert [row["question_id"] for row in log.rows if row["kind"] == "speed"] == [
        f"q{i}" for i in range(30)
    ]
    assert summary["speed"]["question_count"] == 30
    assert all(row["p95"] >= row["p50"] >= 0 for row in summary["speed"]["stages_ms"].values())


def test_token_counter_disables_limits_on_a_clone_only(monkeypatch) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=2)
    tokenizer.enable_padding(length=4)
    from margin.services import tokens

    tokens.load_tokenizer.cache_clear()
    monkeypatch.setattr(
        tokens, "get_flashrank_ranker", lambda: SimpleNamespace(tokenizer=tokenizer)
    )
    monkeypatch.setattr(indexing, "load_tokenizer", tokens.load_tokenizer)
    count = indexing.token_counter()
    assert count("word " * 2049) == 2051
    assert tokenizer.truncation["max_length"] == 2 and tokenizer.padding["length"] == 4
    tokens.load_tokenizer.cache_clear()


def test_unavailable_hardware_is_explicit_and_real_runs_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(provenance, "_machine_probe", Mock(side_effect=PermissionError()))
    machine = provenance.machine_info()
    assert machine["chip"] is None and machine["memory_bytes"] is None
    endpoint = ModelEndpoint("http://localhost", "ollama", "fixed")
    with pytest.raises(ValueError, match="machine"):
        provenance.provenance("commit", "revision", "hash", endpoint, {"setup_names": []})
    smoke = provenance.provenance(
        "commit", "revision", "hash", endpoint, {"setup_names": [], "smoke": True}
    )
    assert smoke["machine"]["chip"] is None


def test_tokenizer_initialization_failure_invalidates_before_embedding(
    offline_run, monkeypatch
) -> None:
    directory, cached, live = offline_run
    monkeypatch.setattr(preparation, "token_counter", Mock(side_effect=RuntimeError("bad archive")))
    with pytest.raises(InvalidRun, match="Tokenizer"):
        runner.run(
            RunOptions(
                setups=("dense",), split="tuning", variant="bad-tokenizer", data_dir=directory
            )
        )
    assert not results.RESULTS_DIR.exists()
    rows = [
        json.loads(line)
        for line in (directory / "runs/bad-tokenizer-tuning.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["status"] == "invalid"
    cached.assert_not_awaited()
    live.assert_not_awaited()


@pytest.mark.parametrize("chunking", ["tokens-256", "tokens-384"])
def test_chunking_reaches_every_setup_and_isolates_index_and_run_identity(
    offline_run, monkeypatch, chunking
) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    from margin.services import tokens

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    monkeypatch.setattr(tokens, "load_tokenizer", lambda: tokenizer)
    directory, _, _ = offline_run
    original = execution.search
    seen = []

    async def capture(question, k, document_id, config, index, query_vector=None):
        seen.append(config.chunking)
        return await original(question, k, document_id, config, index, query_vector)

    monkeypatch.setattr(execution, "search", capture)
    baseline = runner.run(
        RunOptions(setups=tuple(SETUPS), split="tuning", variant="baseline", data_dir=directory)
    )
    before = results.fingerprint(json.loads(baseline.read_text())["provenance"])
    seen.clear()
    path = runner.run(
        RunOptions(
            setups=tuple(SETUPS),
            split="tuning",
            variant="candidate",
            data_dir=directory,
            chunking=chunking,
        )
    )
    summary = json.loads(path.read_text())
    assert seen and set(seen) == {chunking}
    settings = summary["provenance"]["settings"]
    assert settings["chunking"] == chunking
    assert all(config["chunking"] == chunking for config in settings["setups"].values())
    assert results.fingerprint(summary["provenance"]) != before
    assert len(list((directory / "providers").glob("*/indices/*/complete.json"))) == 2


def test_tokenizer_changes_run_identity_and_search_without_rebuilding_storage(
    offline_run, monkeypatch
) -> None:
    from dataclasses import replace

    from margin.services.search import ChromaBm25Index

    directory, cached, _ = offline_run
    options = RunOptions(data_dir=directory, variant="keyword-baseline")
    baseline = json.loads(runner.run(options).read_text())
    marker = next((directory / "providers").glob("*/indices/*/complete.json"))
    stored_marker = (marker.read_bytes(), marker.stat().st_mtime_ns)
    cached.reset_mock()
    add = Mock(side_effect=AssertionError("Tokenizer mode must not rebuild stored chunks"))
    monkeypatch.setattr(ChromaBm25Index, "add", add)
    normalized = replace(options, tokenizer="normalized")
    with pytest.raises(ValueError, match="fingerprint"):
        runner.run(normalized)
    seen = []
    original = execution.search

    async def capture(question, k, document_id, config, index, query_vector=None):
        base = getattr(index, "index", index)
        seen.append((config.tokenizer, base.tokenizer))
        return await original(question, k, document_id, config, index, query_vector)

    monkeypatch.setattr(execution, "search", capture)
    result = runner.run(replace(normalized, variant="keyword-normalized"))
    summary = json.loads(result.read_text())
    settings = summary["provenance"]["settings"]
    assert baseline["provenance"]["settings"]["tokenizer"] == "whitespace"
    assert settings["tokenizer"] == "normalized"
    assert all(config["tokenizer"] == "normalized" for config in settings["setups"].values())
    assert len(seen) == 12 and set(seen) == {("normalized", "normalized")}
    assert list((directory / "providers").glob("*/indices/*/complete.json")) == [marker]
    assert (marker.read_bytes(), marker.stat().st_mtime_ns) == stored_marker
    add.assert_not_called()
    cached.assert_not_awaited()


def test_run_options_are_frozen_and_keep_baseline_defaults() -> None:
    from dataclasses import FrozenInstanceError

    options = RunOptions()
    assert options.tokenizer == "whitespace" and options.chunking == "chars-4000"
    assert options.setups == tuple(SETUPS) and not options.partial
    with pytest.raises(FrozenInstanceError):
        options.tokenizer = "normalized"


@pytest.mark.parametrize(
    "fields",
    [
        {"tokenizer": "unknown"},
        {"chunking": "unknown"},
        {"setups": ()},
        {"setups": ("dense", "dense")},
        {"setups": ("unknown",)},
        {"variant": "../unsafe"},
        {"split": "unknown"},
        {"limit_documents": 0},
        {"limit_questions": -1},
    ],
)
def test_run_options_reject_invalid_choices_before_execution(fields) -> None:
    with pytest.raises(ValueError):
        RunOptions(**fields)
