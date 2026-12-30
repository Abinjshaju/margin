import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI

from evals import provenance, results
from evals.answers import generation as answers
from evals.budget import PaidProviderRefused
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.records import Document, Question
from evals.search import embed_cache, preparation
from evals.search.embed_cache import ModelUnavailable
from evals.search.smoke import FakeRanker
from margin.services import generation, providers
from margin.services.search import pipeline, reranking
from tests.evals.offline import use_memory_library


def _heldout_300() -> list[Question]:
    counts = {
        "basic": 105,
        "semantic": 75,
        "intra_document_reasoning": 24,
        "project_related": 24,
        "constrained": 18,
        "conflicting_info": 12,
        "completeness": 12,
        "miscellaneous": 12,
        "high_level": 6,
        "info_not_found": 12,
    }
    questions = []
    for kind, count in counts.items():
        for i in range(count):
            expected = () if kind in {"high_level", "info_not_found"} else ("doc-a",)
            questions.append(
                Question(f"{kind}-{i:03}", kind, f"amber {kind} {i}", expected, "", ())
            )
    return questions


@pytest.fixture
def offline_answers(tmp_path, monkeypatch):
    documents = [
        Document("doc-a", "wiki", "Amber title", "amber project revenue grew"),
        Document("doc-b", "wiki", "Birch title", "birch project cost fell"),
    ]
    questions = [
        Question("q-1", "basic", "amber", ("doc-a",), "", ()),
        Question("q-2", "high_level", "birch", (), "", ()),
        Question("q-3", "info_not_found", "missing", (), "", ()),
    ]
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        "\n".join(
            json.dumps({"id": d.id, "source": d.source, "title": d.title, "text": d.text})
            for d in documents
        )
        + "\n"
    )
    from evals.dataset.manifest import ids_hash

    manifest = SimpleNamespace(
        revision="test-revision",
        sample_size=2,
        sample_ids_sha256=ids_hash(["doc-a", "doc-b"]),
        source_counts={"wiki": 2},
    )
    use_memory_library(monkeypatch, answers)
    monkeypatch.setattr(preparation, "load_manifest", lambda: manifest)
    monkeypatch.setattr(answers, "load_manifest", lambda: manifest)
    monkeypatch.setattr(answers, "load_questions", lambda *args: questions)
    monkeypatch.setattr(answers, "require_clean_checkout", lambda: "test-commit")
    monkeypatch.setattr(preparation, "token_counter", lambda: lambda text: 10)
    monkeypatch.setattr(answers, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(
        provenance, "machine_info", lambda: {"chip": "test-chip", "memory_bytes": 1024}
    )
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "published")
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: FakeRanker())

    embed_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    chat_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "margin-gemma4")
    monkeypatch.setattr(
        answers,
        "resolve_endpoint",
        lambda job: embed_ep if job == "embedding" else chat_ep,
    )
    monkeypatch.setattr(
        generation,
        "resolve_endpoint",
        lambda job: embed_ep if job == "embedding" else chat_ep,
    )

    async def fake_embed(texts, kind, endpoint=None):
        del kind, endpoint
        return [[1.0, 0.0] if "amber" in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(embed_cache, "embed_texts", AsyncMock(side_effect=fake_embed))
    monkeypatch.setattr(pipeline, "embed_texts", AsyncMock(side_effect=fake_embed))
    return tmp_path, questions, chat_ep


def test_balanced_selection_picks_100_including_unscorable_and_is_order_independent() -> None:
    pool = _heldout_300()
    selected = answers.select_balanced_questions(pool, target=100)
    assert len(selected) == 100
    by_type = {}
    for q in selected:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    assert by_type["high_level"] == 6
    assert by_type["info_not_found"] == 10
    assert sum(by_type.values()) == 100
    assert answers.select_balanced_questions(list(reversed(pool)), target=100) == selected


def test_extract_citations_reads_single_and_grouped_and_counts_invalid() -> None:
    valid, invalid = answers.extract_citations("See [1] and [1, 2, 9, 0].", source_count=2)
    assert valid == [1, 2]
    assert invalid == [9, 0]


def test_phase1_finishes_before_first_chat_call_and_summary_has_no_text(
    offline_answers, monkeypatch
) -> None:
    directory, _, chat_ep = offline_answers
    events: list[str] = []

    from evals.answers import retrieval as answers_retrieval

    original_search = answers_retrieval.search

    async def tracked_search(*args, **kwargs):
        events.append("search")
        return await original_search(*args, **kwargs)

    monkeypatch.setattr(answers_retrieval, "search", tracked_search)

    def chat_handler(request: httpx.Request) -> httpx.Response:
        events.append("chat")
        return httpx.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 0,
                "model": chat_ep.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Answer [1, 9]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    transport = httpx.MockTransport(chat_handler)
    client = AsyncOpenAI(
        api_key=chat_ep.api_key,
        base_url=chat_ep.base_url,
        http_client=httpx.AsyncClient(transport=transport),
    )
    monkeypatch.setattr(generation, "get_client", lambda ep: client)

    path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",), split="heldout", variant="baseline", data_dir=directory
        )
    )
    assert path == results.RESULTS_DIR / "baseline-answers.json"

    first_chat = events.index("chat")
    assert all(ev == "search" for ev in events[:first_chat])
    assert events.count("search") == 3 and events.count("chat") == 3

    summary = json.loads(path.read_text())
    assert summary["status"] == "complete"
    assert summary["question_count"] == 3
    assert summary["failed_count"] == 0
    assert summary["provenance"]["context_limit"] == answers.CONTEXT_LIMIT == 16384
    assert summary["citations"]["total_valid_citations"] == 3
    assert summary["citations"]["total_invalid_citations"] == 3
    assert summary["citations"]["expected_citations"] == 1
    encoded = json.dumps(summary)
    assert "amber project revenue grew" not in encoded
    assert "Answer [1, 9]." not in encoded


def test_context_limit_or_length_finish_invalidates_run(offline_answers, monkeypatch) -> None:
    directory, _, _ = offline_answers
    monkeypatch.setattr(
        answers,
        "generate_answer_details",
        AsyncMock(
            return_value=generation.GeneratedAnswer(
                text="Cut off",
                citations=[],
                prompt_tokens=16300,
                completion_tokens=84,
                finish_reason="stop",
            )
        ),
    )
    too_long = RunOptions(
        setups=("hybrid-rerank",), split="heldout", variant="too-long", data_dir=directory
    )
    with pytest.raises(InvalidRun, match="context"):
        answers.run_answers(too_long)
    assert not results.RESULTS_DIR.exists()
    rows = [
        json.loads(line)
        for line in (directory / "runs/too-long-answers.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["status"] == "invalid"
    with pytest.raises(InvalidRun, match="invalid"):
        answers.run_answers(too_long)

    monkeypatch.setattr(
        answers,
        "generate_answer_details",
        AsyncMock(
            return_value=generation.GeneratedAnswer(
                text="Truncated",
                citations=[],
                prompt_tokens=100,
                completion_tokens=50,
                finish_reason="length",
            )
        ),
    )
    len_stop = RunOptions(
        setups=("hybrid-rerank",), split="heldout", variant="len-stop", data_dir=directory
    )
    with pytest.raises(InvalidRun, match="length"):
        answers.run_answers(len_stop)
    assert not results.RESULTS_DIR.exists()
    len_rows = [
        json.loads(line)
        for line in (directory / "runs/len-stop-answers.jsonl").read_text().splitlines()
    ]
    assert len_rows[-1]["status"] == "invalid"
    with pytest.raises(InvalidRun, match="invalid"):
        answers.run_answers(len_stop)


def test_empty_answer_is_recorded_as_failure_not_skipped(offline_answers, monkeypatch) -> None:
    directory, _, _ = offline_answers
    monkeypatch.setattr(
        answers,
        "generate_answer_details",
        AsyncMock(
            return_value=generation.GeneratedAnswer(
                text="   ",
                citations=[],
                prompt_tokens=20,
                completion_tokens=0,
                finish_reason="stop",
            )
        ),
    )
    path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",), split="heldout", variant="empty-ans", data_dir=directory
        )
    )
    summary = json.loads(path.read_text())
    assert summary["question_count"] == 3
    assert summary["failed_count"] == 3
    rows = [
        json.loads(line)
        for line in (directory / "runs/empty-ans-answers.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "answer"
    ]
    assert len(rows) == 3 and all(row["failed"] is True for row in rows)


def test_resume_repeats_no_chat_call_and_partial_never_publishes(
    offline_answers, monkeypatch
) -> None:
    directory, _, _ = offline_answers
    calls = 0
    fail = True

    async def flaky_chat(question, context):
        nonlocal calls
        calls += 1
        if fail and calls == 2:
            raise RuntimeError("chat interrupted")
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    monkeypatch.setattr(answers, "generate_answer_details", flaky_chat)
    with pytest.raises(RuntimeError, match="chat interrupted"):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",),
                split="heldout",
                variant="resume-test",
                data_dir=directory,
            )
        )
    assert not results.RESULTS_DIR.exists()

    calls = 0
    fail = False
    path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",), split="heldout", variant="resume-test", data_dir=directory
        )
    )
    assert calls == 2  # only q-2 and q-3 remain; q-1 is not repeated
    assert json.loads(path.read_text())["question_count"] == 3

    # Partial run writes under data_dir/runs and is marked partial.
    partial_path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant="part-test",
            data_dir=directory,
            limit_questions=1,
        )
    )
    assert partial_path.parent == directory / "runs"
    assert json.loads(partial_path.read_text())["status"] == "partial"


def test_paid_chat_host_is_refused_at_zero_budget(offline_answers, monkeypatch) -> None:
    directory, _, _ = offline_answers
    paid = providers.ModelEndpoint(None, "sk-secret", "gpt-4o-mini")
    embed = providers.ModelEndpoint("http://localhost", "o", "m")
    monkeypatch.setattr(
        answers,
        "resolve_endpoint",
        lambda job: paid if job == "chat" else embed,
    )
    with pytest.raises(PaidProviderRefused):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",),
                split="heldout",
                variant="paid-chat",
                data_dir=directory,
                max_cost=0.0,
            )
        )


def test_expand_option_alters_provenance_and_expands_retrieval(
    offline_answers, monkeypatch
) -> None:
    directory, _, _ = offline_answers

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)

    base_opts = RunOptions(
        setups=("hybrid-rerank",), split="heldout", variant="exp", data_dir=directory
    )
    exp_opts = RunOptions(
        setups=("hybrid-rerank",),
        split="heldout",
        variant="exp",
        data_dir=directory,
        expand=True,
    )
    assert base_opts.settings()["expand"] is False
    assert exp_opts.settings()["expand"] is True
    assert base_opts.retrieval_config.expand is False
    assert exp_opts.retrieval_config.expand is True

    answers.run_answers(exp_opts)
    # Resuming the same variant without --expand must be refused due to provenance mismatch.
    with pytest.raises(ValueError, match="fingerprint"):
        answers.run_answers(base_opts)


def test_expand_prompt_budget_change_refuses_resume(offline_answers, monkeypatch) -> None:
    directory, _, _ = offline_answers

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)

    exp_opts = RunOptions(
        setups=("hybrid-rerank",),
        split="heldout",
        variant="exp-budget",
        data_dir=directory,
        expand=True,
    )
    monkeypatch.setenv("MARGIN_PROMPT_TOKENS", "4000")
    answers.run_answers(exp_opts)

    monkeypatch.setenv("MARGIN_PROMPT_TOKENS", "2000")
    with pytest.raises(ValueError, match="fingerprint"):
        answers.run_answers(exp_opts)


def test_steps_option_records_queries_handles_unusable_plan_and_stops_on_unavailable(
    offline_answers, monkeypatch
) -> None:
    from evals.search.embed_cache import ModelUnavailable
    from margin.services.planning import PlanningUnavailableError, UnusablePlanError

    directory, _, _ = offline_answers

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    async def fake_plan(question: str) -> list[str]:
        return [f"{question} synonym"]

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)
    monkeypatch.setattr(answers, "request_search_plan", fake_plan)

    steps_opts = RunOptions(
        setups=("hybrid-rerank",),
        split="heldout",
        variant="steps-test",
        data_dir=directory,
        steps=True,
    )
    assert steps_opts.settings()["steps"] is True
    assert steps_opts.retrieval_config.steps is True

    summary_path = answers.run_answers(steps_opts)
    summary = json.loads(summary_path.read_text())
    assert summary["plan_failures"] == 0
    rows = [
        json.loads(line)
        for line in (directory / "runs/steps-test-answers.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "retrieval"
    ]
    assert rows and all("planned_queries" in row and not row.get("plan_failed") for row in rows)

    # Unusable plan (bad JSON / empty after filter) falls back to plain search & sets plan_failed.
    async def unusable_plan(_question: str) -> list[str]:
        raise UnusablePlanError("empty queries")

    monkeypatch.setattr(answers, "request_search_plan", unusable_plan)
    unusable_path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant="steps-unusable",
            data_dir=directory,
            steps=True,
        )
    )
    unusable_summary = json.loads(unusable_path.read_text())
    assert unusable_summary["plan_failures"] == 3
    unusable_rows = [
        json.loads(line)
        for line in (directory / "runs/steps-unusable-answers.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "retrieval"
    ]
    assert len(unusable_rows) == 3 and all(r.get("plan_failed") is True for r in unusable_rows)

    # Provider error / timeout stops with resumable ModelUnavailable.
    async def unavailable_plan(_question: str) -> list[str]:
        raise PlanningUnavailableError("timeout")

    monkeypatch.setattr(answers, "request_search_plan", unavailable_plan)
    with pytest.raises(ModelUnavailable):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",),
                split="heldout",
                variant="steps-fail",
                data_dir=directory,
                steps=True,
            )
        )


def test_steps_reuses_saved_plan_on_resume_without_replanning(offline_answers, monkeypatch) -> None:
    directory, _, _ = offline_answers

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    plan_calls = 0

    async def fake_plan(_question: str) -> list[str]:
        nonlocal plan_calls
        plan_calls += 1
        return ["first plan"]

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)
    monkeypatch.setattr(answers, "request_search_plan", fake_plan)

    from evals.search.embed_cache import EmbeddingCache

    orig_embed = EmbeddingCache.embed

    async def interrupt_embed(self, texts, kind, ep, max_cost):
        if kind == "query":
            raise RuntimeError("interrupted after planning")
        return await orig_embed(self, texts, kind, ep, max_cost)

    monkeypatch.setattr(EmbeddingCache, "embed", interrupt_embed)
    opts = RunOptions(
        setups=("hybrid-rerank",),
        split="heldout",
        variant="steps-resume",
        data_dir=directory,
        steps=True,
    )
    with pytest.raises(RuntimeError, match="interrupted after planning"):
        answers.run_answers(opts)
    assert plan_calls == 1

    # Verify plan row was persisted before embedding failed.
    plan_rows = [
        json.loads(line)
        for line in (directory / "runs/steps-resume-answers.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "plan"
    ]
    assert len(plan_rows) == 1 and plan_rows[0]["planned_queries"] == ["first plan"]

    # Resume: first question must reuse saved plan without calling planner.
    monkeypatch.setattr(EmbeddingCache, "embed", orig_embed)

    async def resume_plan(question: str) -> list[str]:
        nonlocal plan_calls
        plan_calls += 1
        if question == "amber":
            raise AssertionError("planner called again for already-planned question")
        return [f"planned {question}"]

    plan_calls = 0
    monkeypatch.setattr(answers, "request_search_plan", resume_plan)
    answers.run_answers(opts)
    assert plan_calls == 2  # only remaining 2 questions planned

    ret_rows = [
        json.loads(line)
        for line in (directory / "runs/steps-resume-answers.jsonl").read_text().splitlines()
        if json.loads(line)["kind"] == "retrieval"
    ]
    assert ret_rows[0]["planned_queries"] == ["first plan"]


def test_wrapping_search_does_not_disable_planned_queries(offline_answers, monkeypatch) -> None:
    from evals.answers import retrieval as answers_retrieval
    from margin.services.search import steps as search_steps

    directory, _, _ = offline_answers
    searched_queries: list[str] = []
    original_step_search = search_steps.search

    async def wrapped_search(question, k, document_id, config, index, query_vector=None):
        searched_queries.append(question)
        return await original_step_search(question, k, document_id, config, index, query_vector)

    monkeypatch.setattr(search_steps, "search", wrapped_search)
    monkeypatch.setattr(answers_retrieval, "search", wrapped_search)

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    async def fake_plan(question: str) -> list[str]:
        return [f"{question} planned_term"]

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)
    monkeypatch.setattr(answers, "request_search_plan", fake_plan)

    opts = RunOptions(
        setups=("hybrid-rerank",),
        split="heldout",
        variant="wrapped-steps",
        data_dir=directory,
        steps=True,
        limit_questions=1,
    )
    answers.run_answers(opts)
    assert len(searched_queries) == 2
    assert searched_queries[1].endswith("planned_term")


def test_answers_cli_parses_options(monkeypatch) -> None:
    import sys

    from evals import __main__

    captured: list[RunOptions] = []

    def fake_run(options: RunOptions):
        captured.append(options)
        return results.RESULTS_DIR / "v-answers.json"

    monkeypatch.setattr(answers, "run_answers", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals",
            "answers",
            "--variant",
            "v1",
            "--chunking",
            "tokens-384",
            "--limit-questions",
            "5",
        ],
    )
    __main__.main()
    assert len(captured) == 1
    assert captured[0].variant == "v1"
    assert captured[0].chunking == "tokens-384"
    assert captured[0].limit_questions == 5


def test_missing_usage_from_chat_server_invalidates_run(offline_answers, monkeypatch) -> None:
    directory, _, chat_ep = offline_answers
    client = AsyncOpenAI(
        api_key=chat_ep.api_key,
        base_url=chat_ep.base_url,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "id": "chat-1",
                        "object": "chat.completion",
                        "created": 0,
                        "model": chat_ep.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "Answer [1]."},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            )
        ),
    )
    monkeypatch.setattr(generation, "get_client", lambda ep: client)
    no_usage = RunOptions(
        setups=("hybrid-rerank",), split="heldout", variant="no-usage", data_dir=directory
    )
    with pytest.raises(InvalidRun, match="usage"):
        answers.run_answers(no_usage)
    rows = [
        json.loads(line)
        for line in (directory / "runs/no-usage-answers.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["status"] == "invalid"
    with pytest.raises(InvalidRun, match="invalid"):
        answers.run_answers(no_usage)


def test_prompt_estimate_plus_reserve_exceeding_context_invalidates_before_chat(
    offline_answers, monkeypatch
) -> None:
    directory, _, _ = offline_answers
    chat_mock = AsyncMock(side_effect=AssertionError("Chat server must not be called"))
    monkeypatch.setattr(answers, "generate_answer_details", chat_mock)
    monkeypatch.setattr(answers, "count_tokens", lambda text: 15000)
    with pytest.raises(InvalidRun, match="context"):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",), split="heldout", variant="est-over", data_dir=directory
            )
        )
    chat_mock.assert_not_awaited()


def test_prompt_hash_reflects_user_message_formatting(monkeypatch) -> None:
    before = answers.prompt_template_hash()
    monkeypatch.setattr(
        generation,
        "_prepare_grounded_request",
        lambda q, ctx: (f"CHANGED: {q}", []),
    )
    after = answers.prompt_template_hash()
    assert before != after


def test_chat_connection_error_raises_resumable_model_unavailable(
    offline_answers, monkeypatch
) -> None:
    directory, _, chat_ep = offline_answers
    client = AsyncOpenAI(
        api_key=chat_ep.api_key,
        base_url=chat_ep.base_url,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline"))
            )
        ),
    )
    monkeypatch.setattr(generation, "get_client", lambda ep: client)
    with pytest.raises(ModelUnavailable, match="resum"):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",), split="heldout", variant="conn-err", data_dir=directory
            )
        )


@pytest.mark.parametrize("bad_passages", [0, -1, 26])
def test_run_options_rejects_out_of_range_passages(bad_passages: int) -> None:
    with pytest.raises(ValueError, match="passages"):
        RunOptions(passages=bad_passages)


def test_answers_passages_option_cuts_retrieved_records_mean_chars_and_blocks_resume(
    offline_answers, monkeypatch
) -> None:
    directory, _, chat_ep = offline_answers
    from evals.answers import retrieval as answers_retrieval

    seen_k: list[int] = []
    original_search = answers_retrieval.search

    async def tracked_search(question, k, document_id, config, index, query_vector=None):
        seen_k.append(k)
        return await original_search(question, k, document_id, config, index, query_vector)

    monkeypatch.setattr(answers_retrieval, "search", tracked_search)
    monkeypatch.setattr(
        answers,
        "generate_answer_details",
        AsyncMock(return_value=generation.GeneratedAnswer("Answer [1].", [], 30, 10, "stop")),
    )

    path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant="p10",
            passages=10,
            data_dir=directory,
        )
    )
    assert path.name == "p10-answers.json"
    assert seen_k and set(seen_k) == {10}
    summary = json.loads(path.read_text())
    assert summary["provenance"]["settings"]["passages"] == 10
    assert summary["mean_passage_chars"] > 0

    with pytest.raises(ValueError, match="fingerprint"):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",),
                split="heldout",
                variant="p10",
                passages=5,
                data_dir=directory,
            )
        )


def test_answers_tuning_split_writes_tuning_named_files_and_loads_tuning_questions(
    offline_answers, monkeypatch
) -> None:
    directory, _, _ = offline_answers
    seen_splits: list[str] = []
    original_load = answers.load_questions

    def tracked_load(data_dir, split):
        seen_splits.append(split)
        return original_load(data_dir, "heldout")

    monkeypatch.setattr(answers, "load_questions", tracked_load)
    monkeypatch.setattr(
        answers,
        "generate_answer_details",
        AsyncMock(return_value=generation.GeneratedAnswer("Answer [1].", [], 30, 10, "stop")),
    )

    path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="tuning",
            variant="tune-test",
            passages=8,
            data_dir=directory,
        )
    )
    assert seen_splits == ["tuning"]
    assert path.name == "tune-test-tuning-answers.json"
    assert (directory / "runs" / "tune-test-tuning-answers.jsonl").exists()
    summary = json.loads(path.read_text())
    assert summary["provenance"]["settings"]["split"] == "tuning"
    assert summary["provenance"]["settings"]["passages"] == 8


def _setup_30_doc_cli_env(tmp_path: Path, monkeypatch) -> tuple[Path, list[list[str]], list[int]]:
    from evals.dataset.manifest import ids_hash

    documents = [
        Document(f"doc-{i:02d}", "wiki", f"Title {i:02d}", f"amber note {i:02d} " + "z" * (i + 1))
        for i in range(30)
    ]
    heldout_qs = [
        Question("hq-1", "basic", "amber note", ("doc-00",), "", ()),
        Question("hq-2", "high_level", "amber", ("doc-01",), "", ()),
    ]
    tuning_qs = [Question("tq-1", "basic", "amber", ("doc-02",), "", ())]

    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        "\n".join(
            json.dumps({"id": d.id, "source": d.source, "title": d.title, "text": d.text})
            for d in documents
        )
        + "\n"
    )
    manifest = SimpleNamespace(
        revision="test-revision",
        sample_size=len(documents),
        sample_ids_sha256=ids_hash([d.id for d in documents]),
        source_counts={"wiki": len(documents)},
    )
    use_memory_library(monkeypatch, answers)
    monkeypatch.setattr(preparation, "load_manifest", lambda: manifest)
    monkeypatch.setattr(answers, "load_manifest", lambda: manifest)
    monkeypatch.setattr(
        answers,
        "load_questions",
        lambda _dir, split: heldout_qs if split == "heldout" else tuning_qs,
    )
    monkeypatch.setattr(answers, "require_clean_checkout", lambda: "test-commit")
    monkeypatch.setattr(preparation, "token_counter", lambda: lambda text: 10)
    monkeypatch.setattr(answers, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(
        provenance, "machine_info", lambda: {"chip": "test-chip", "memory_bytes": 1024}
    )
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "published")

    ranker_inputs: list[list[str]] = []

    class SpyRanker:
        def rerank(self, request):
            ranker_inputs.append([p["text"] for p in request.passages])
            return [
                {"id": p["id"], "text": p["text"], "meta": p["meta"], "score": 1.0 - idx * 0.01}
                for idx, p in enumerate(request.passages)
            ]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SpyRanker())
    embed_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    chat_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "margin-gemma4")
    monkeypatch.setattr(
        answers, "resolve_endpoint", lambda job: embed_ep if job == "embedding" else chat_ep
    )
    monkeypatch.setattr(
        generation, "resolve_endpoint", lambda job: embed_ep if job == "embedding" else chat_ep
    )

    async def fake_embed(texts, kind, endpoint=None):
        del kind, endpoint
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embed_cache, "embed_texts", AsyncMock(side_effect=fake_embed))
    monkeypatch.setattr(pipeline, "embed_texts", AsyncMock(side_effect=fake_embed))
    return tmp_path, ranker_inputs, [len(d.text) for d in documents]


def test_answers_cli_defaults_match_explicit_5_heldout_and_cut_to_n_on_25_plus_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    import sys

    from evals import cli

    data_dir, ranker_inputs, _ = _setup_30_doc_cli_env(tmp_path, monkeypatch)
    seen_calls: dict[str, list[tuple[str, list[dict[str, str]], list[str]]]] = {
        "omitted": [],
        "explicit": [],
        "p10": [],
    }
    current_tag = "omitted"

    async def spy_generate(question: str, context: list[dict[str, Any]]):
        messages, _ = generation.build_grounded_messages(question, context)
        seen_calls[current_tag].append(
            (question, messages, [str(c["document_id"]) for c in context])
        )
        return generation.GeneratedAnswer("Answer [1].", [], 40, 10, "stop")

    monkeypatch.setattr(answers, "generate_answer_details", spy_generate)

    for tag, argv in (
        ("omitted", ["evals", "answers", "--variant", "omitted", "--data-dir", str(data_dir)]),
        (
            "explicit",
            [
                "evals",
                "answers",
                "--variant",
                "explicit",
                "--passages",
                "5",
                "--split",
                "heldout",
                "--data-dir",
                str(data_dir),
            ],
        ),
        (
            "p10",
            [
                "evals",
                "answers",
                "--variant",
                "p10",
                "--passages",
                "10",
                "--data-dir",
                str(data_dir),
            ],
        ),
    ):
        current_tag = tag
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()

    published = data_dir / "published"
    assert (published / "omitted-answers.json").exists()
    assert (published / "explicit-answers.json").exists()
    assert (data_dir / "runs" / "omitted-answers.jsonl").exists()
    assert (data_dir / "runs" / "explicit-answers.jsonl").exists()

    # Omitted CLI options give the exact same questions, ordered passages, and built messages
    assert seen_calls["omitted"] == seen_calls["explicit"]
    assert all(len(docs) == 5 for _, _, docs in seen_calls["omitted"])

    # N=10 sends 10 passages while reranker still receives the 25 candidates in groups of 4
    assert all(len(docs) == 10 for _, _, docs in seen_calls["p10"])
    assert len(ranker_inputs) == 42  # 2 questions x 3 runs x 7 groups (4,4,4,4,4,4,1)
    assert [len(cands) for cands in ranker_inputs[:7]] == [4, 4, 4, 4, 4, 4, 1]
    assert ranker_inputs[:7] == ranker_inputs[28:35]
    assert ranker_inputs[7:14] == ranker_inputs[35:42]
    assert [docs[:5] for _, _, docs in seen_calls["p10"]] == [
        docs for _, _, docs in seen_calls["explicit"]
    ]

    # Exact character mean check
    p10_rows = [
        row
        for row in results.read_jsonl(data_dir / "runs" / "p10-answers.jsonl")
        if row.get("kind") == "answer"
    ]
    expected_mean = sum(
        sum(len(chunk["text"]) for chunk in row["retrieved_chunks"]) for row in p10_rows
    ) / len(p10_rows)
    p10_summary = json.loads((published / "p10-answers.json").read_text())
    assert p10_summary["mean_passage_chars"] == pytest.approx(expected_mean)


def test_select_unused_questions_disjoint_deterministic_and_handles_exhausted_types() -> None:
    from evals.answers.question_selection import select_balanced_questions, select_unused_questions
    from evals.records import Question

    pool = [
        *[Question(f"rare-{i}", "rare", f"Rare {i}?", ("d1",), "A", ("fact",)) for i in range(5)],
        *[Question(f"med-{i}", "medium", f"Med {i}?", ("d1",), "A", ("fact",)) for i in range(80)],
        *[Question(f"com-{i}", "common", f"Com {i}?", ("d1",), "A", ("fact",)) for i in range(150)],
    ]
    first = select_balanced_questions(pool, target=100)
    unused = select_unused_questions(pool, target=100)

    assert len(first) == 100
    assert len(unused) == 100
    assert {q.id for q in first}.isdisjoint({q.id for q in unused})
    assert all(q.type != "rare" for q in unused)
    assert unused == select_unused_questions(list(reversed(pool)), target=100)

    # A smaller request must still avoid all of the first 100, not just its first few.
    small = select_unused_questions(pool, target=10)
    assert len(small) == 10
    assert {q.id for q in first}.isdisjoint({q.id for q in small})

    for target in (10, 100):
        with pytest.raises(ValueError, match="unused"):
            select_unused_questions(first, target=target)


def test_unused_questions_option_identity_partial_and_tuning_refusal(
    offline_answers, monkeypatch
) -> None:
    from evals.answers import question_selection
    from evals.cli import main as evals_main
    from evals.records import Question

    directory, _, _ = offline_answers
    assert "questions" not in RunOptions(split="heldout", questions="first").settings()
    assert RunOptions(split="heldout", questions="unused").settings()["questions"] == "unused"

    with pytest.raises(ValueError, match="heldout"):
        RunOptions(split="tuning", questions="unused")

    monkeypatch.setattr(
        "sys.argv",
        ["evals", "answers", "--variant", "bad", "--split", "tuning", "--questions", "unused"],
    )
    with pytest.raises(SystemExit) as exc_info:
        evals_main()
    assert exc_info.value.code != 0

    # Pool of 6 questions with target=3 so 3 remain for unused, then --limit-questions 1 truncates.
    six_questions = [
        Question(f"q-{i}", "basic", "amber", ("doc-a",), "Gold", ("fact",)) for i in range(1, 7)
    ]
    monkeypatch.setattr(answers, "load_questions", lambda *_a: six_questions)
    monkeypatch.setattr(question_selection, "ANSWER_QUESTION_COUNT", 3)

    async def fake_chat(question, context):
        del question, context
        return generation.GeneratedAnswer("Answer [1]", [], 30, 5, "stop")

    monkeypatch.setattr(answers, "generate_answer_details", fake_chat)
    partial_path = answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant="unused-part",
            data_dir=directory,
            questions="unused",
            limit_questions=1,
        )
    )
    assert json.loads(partial_path.read_text())["status"] == "partial"
