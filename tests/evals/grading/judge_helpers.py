import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import AsyncOpenAI

from evals import results
from evals.answers import generation as answers
from evals.dataset.manifest import ids_hash
from evals.grading import judge, labels
from evals.grading.rate_limits import RateLimiter
from evals.options import RunOptions
from evals.records import Document, Question
from evals.search import preparation
from evals.search.smoke import FakeRanker
from margin.services import generation, providers
from margin.services.search import pipeline, reranking
from tests.evals.offline import use_memory_library


def write_answer_logs(
    tmp_path: Path,
    monkeypatch,
    *,
    before_text: str = "Answer [1].",
    after_text: str = "Better answer [1].",
    extra_questions: int = 0,
):
    documents = [Document("doc-a", "wiki", "Amber title", "amber project revenue grew")]
    questions = [
        Question("q-1", "basic", "amber", ("doc-a",), "Revenue grew.", ("Revenue grew.", "Q1 up.")),
        Question("q-2", "info_not_found", "missing", (), "Cannot tell.", ()),
    ]
    for i in range(extra_questions):
        kind = "semantic" if i % 2 == 0 else "info_not_found"
        expected = ("doc-a",) if kind != "info_not_found" else ()
        facts = ("Fact A",) if kind != "info_not_found" else ()
        questions.append(Question(f"q-x-{i:02}", kind, f"amber {i}", expected, "Ref", facts))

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
        sample_size=1,
        sample_ids_sha256=ids_hash(["doc-a"]),
        source_counts={"wiki": 1},
    )
    use_memory_library(monkeypatch, answers)
    monkeypatch.setattr(preparation, "load_manifest", lambda: manifest)
    monkeypatch.setattr(answers, "load_manifest", lambda: manifest)
    monkeypatch.setattr(answers, "load_questions", lambda *args: questions)
    monkeypatch.setattr(answers, "require_clean_checkout", lambda: "test-commit")
    monkeypatch.setattr(preparation, "token_counter", lambda: lambda text: 10)
    monkeypatch.setattr(answers, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(
        "evals.provenance.machine_info", lambda: {"chip": "test-chip", "memory_bytes": 1024}
    )
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "published")
    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: FakeRanker())

    embed_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    chat_ep = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "margin-gemma4")
    judge_ep = providers.ModelEndpoint("https://api.groq.com/openai/v1", "groq-test", "gpt-oss")
    monkeypatch.setattr(
        answers, "resolve_endpoint", lambda job: embed_ep if job == "embedding" else chat_ep
    )
    monkeypatch.setattr(judge, "resolve_endpoint", lambda job: judge_ep)
    monkeypatch.setattr(judge, "load_questions", lambda *args: questions)
    monkeypatch.setattr(labels, "load_questions", lambda *args: questions)

    async def fake_embed(texts, kind, endpoint=None):
        del kind, endpoint
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("evals.search.embed_cache.embed_texts", AsyncMock(side_effect=fake_embed))
    monkeypatch.setattr(pipeline, "embed_texts", AsyncMock(side_effect=fake_embed))

    for variant, text in (("before", before_text), ("after", after_text)):
        monkeypatch.setattr(
            answers,
            "generate_answer_details",
            AsyncMock(return_value=generation.GeneratedAnswer(text, [], 20, 5, "stop")),
        )
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",), split="heldout", variant=variant, data_dir=tmp_path
            )
        )
    return tmp_path, questions, judge_ep


def make_judge_client(judge_ep: providers.ModelEndpoint, handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=judge_ep.api_key,
        base_url=judge_ep.base_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def fast_limiter() -> RateLimiter:
    clock = FakeClock()
    return RateLimiter(rpm=100, tpm=1_000_000, clock=clock, sleep=clock.sleep)
