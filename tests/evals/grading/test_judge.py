import json
from unittest.mock import AsyncMock

import httpx
import pytest

from evals import results
from evals.answers import generation as answers
from evals.budget import PaidProviderRefused
from evals.grading import judge
from evals.grading.rate_limits import RateLimiter
from evals.options import RunOptions
from evals.search.embed_cache import ModelUnavailable
from margin.services import providers
from tests.evals.grading.judge_helpers import (
    FakeClock,
    fast_limiter,
    make_judge_client,
    write_answer_logs,
)


def test_judge_retries_malformed_once_and_skips_empty_answers(tmp_path, monkeypatch) -> None:
    directory, _, judge_ep = write_answer_logs(
        tmp_path, monkeypatch, before_text="   ", after_text="Valid answer [1]."
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode())
        assert body["temperature"] == 0
        assert body["response_format"] == {"type": "json_object"}
        assert "before" not in json.dumps(body["messages"])
        if calls == 1:
            content = "not valid json"
        elif calls == 2:
            content = '{"correct": true, "facts": [true, true], "declined": false}'
        else:
            content = '{"correct": false, "facts": [], "declined": true}'
        return httpx.Response(
            200,
            json={
                "id": f"j-{calls}",
                "object": "chat.completion",
                "created": 0,
                "model": judge_ep.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    path = judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    assert path == results.RESULTS_DIR / "before-vs-after-grades.json"
    assert calls == 3
    summary = json.loads(path.read_text())
    assert summary["variants"]["before"]["correct_rate"] == 0.0
    assert summary["variants"]["before"]["mean_completeness"] == 0.0
    assert summary["variants"]["after"]["correct_rate"] == 0.5


def test_judge_groq_json_validate_failed_retries_once_then_fails_malformed(
    tmp_path, monkeypatch
) -> None:
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={"error": {"message": "Failed to validate JSON", "code": "json_validate_failed"}},
        )

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    path = judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    assert calls == 8  # 4 items * 2 attempts each
    rows = results.read_jsonl(directory / "runs/before-vs-after-grades.jsonl")
    req_rows = [r for r in rows if r["kind"] == "request"]
    assert len(req_rows) == 8 and all(
        r["tokens"] > 0 and r["outcome"] == "malformed" for r in req_rows
    )
    summary = json.loads(path.read_text())
    assert summary["variants"]["before"]["failure_reasons"] == {"malformed": 2, "too_large": 0}
    assert summary["variants"]["after"]["failure_reasons"] == {"malformed": 2, "too_large": 0}


def test_judge_twice_malformed_records_attempts_and_estimated_tokens_when_usage_missing(
    tmp_path, monkeypatch
) -> None:
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": "j",
                "object": "chat.completion",
                "created": 0,
                "model": judge_ep.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "bad"}}],
            },
        )

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    path = judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    assert calls == 8
    rows = results.read_jsonl(directory / "runs/before-vs-after-grades.jsonl")
    grade_rows = [r for r in rows if r["kind"] == "grade"]
    req_rows = [r for r in rows if r["kind"] == "request"]
    assert all(r["attempts"] == 2 and r["failure_reason"] == "malformed" for r in grade_rows)
    assert len(req_rows) == 8 and all(
        r["tokens"] > 0 and r["outcome"] == "malformed" for r in req_rows
    )
    assert json.loads(path.read_text())["variants"]["before"]["failure_reasons"]["malformed"] == 2


def test_judge_too_large_for_tpm_makes_no_call_and_records_too_large(tmp_path, monkeypatch) -> None:
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    limiter = RateLimiter(tpm=100, clock=lambda: 100.0, sleep=AsyncMock())
    path = judge.run_judge("before", "after", data_dir=directory, limiter=limiter)
    assert calls == 0
    summary = json.loads(path.read_text())
    assert summary["variants"]["before"]["failure_reasons"] == {"malformed": 0, "too_large": 2}


@pytest.mark.parametrize("failure", ["connect", "status_500"])
def test_judge_connection_or_status_error_records_error_request_row_and_raises_model_unavailable(
    tmp_path, monkeypatch, failure
) -> None:
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if failure == "connect":
            raise httpx.ConnectError("offline")
        return httpx.Response(500, json={"error": "server error"})

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    with pytest.raises(ModelUnavailable, match="resum"):
        judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    rows = results.read_jsonl(directory / "runs/before-vs-after-grades.jsonl")
    req_rows = [r for r in rows if r["kind"] == "request"]
    assert len(req_rows) == 1 and req_rows[0]["outcome"] == "error" and req_rows[0]["tokens"] > 0
    assert not [r for r in rows if r["kind"] == "grade"]


def test_judge_same_day_and_next_day_resume_from_request_rows(tmp_path, monkeypatch) -> None:
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    clock = FakeClock()
    calls = 0
    send_429 = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, send_429
        calls += 1
        if send_429:
            send_429 = False
            return httpx.Response(429, headers={"retry-after": "3"}, json={"error": "rl"})
        user_msg = json.loads(request.content.decode())["messages"][1]["content"]
        content = (
            '{"correct": true, "facts": [true, true], "declined": false}'
            if '"number": 2' in user_msg
            else '{"correct": false, "facts": [], "declined": true}'
        )
        return httpx.Response(
            200,
            json={
                "id": "j",
                "object": "chat.completion",
                "created": 0,
                "model": judge_ep.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    limiter1 = RateLimiter(rpd=2, clock=clock, sleep=clock.sleep)
    assert judge.run_judge("before", "after", data_dir=directory, limiter=limiter1) is None
    assert clock.slept == [3.0]

    # Same day with rpd=2: immediately hits daily limit without making a call.
    calls = 0
    limiter_same = RateLimiter(rpd=2, clock=clock, sleep=clock.sleep)
    assert judge.run_judge("before", "after", data_dir=directory, limiter=limiter_same) is None
    assert calls == 0

    # Next UTC day with rpd=3: old-day rows do not count; 3 remaining items all finish.
    clock.now += 86_400.0
    limiter_next = RateLimiter(rpd=3, clock=clock, sleep=clock.sleep)
    path = judge.run_judge("before", "after", data_dir=directory, limiter=limiter_next)
    assert path is not None and calls == 3


def _tamper_answer_log(rows: list[dict], mismatch: str) -> list[dict]:
    if mismatch == "unfinished":
        return [r for r in rows if r.get("kind") != "status"]
    if mismatch == "invalid":
        rows[-1]["status"] = "invalid"
        return rows
    if mismatch == "questions":
        return [r for r in rows if r.get("question_id") != "q-2"]
    if mismatch == "chat_model":
        rows[0]["provenance"]["models"]["chat"] = "other-chat"
        return rows
    if mismatch == "embedding_model":
        rows[0]["provenance"]["models"]["embedding"] = "other-embed"
        return rows
    if mismatch == "row_fingerprint":
        for row in rows:
            if row.get("kind") == "answer":
                row["fingerprint"] = "tampered"
                break
        return rows
    if mismatch == "duplicate_row":
        ans = next(r for r in rows if r.get("kind") == "answer")
        rows.insert(-1, dict(ans))
        return rows
    rows[0]["provenance"][mismatch] = "changed"
    return rows


@pytest.mark.parametrize(
    "mismatch",
    [
        "missing",
        "unfinished",
        "invalid",
        "questions",
        "chat_model",
        "embedding_model",
        "prompt_sha256",
        "context_limit",
        "dataset_revision",
        "sample_hash",
        "sample_text_hash",
        "provider_fingerprint",
        "chat_provider_fingerprint",
        "row_fingerprint",
        "duplicate_row",
    ],
)
def test_judge_refuses_invalid_or_mismatched_answer_logs(tmp_path, monkeypatch, mismatch) -> None:
    directory, _, _ = write_answer_logs(tmp_path, monkeypatch)
    after_path = directory / "runs/after-answers.jsonl"
    if mismatch == "missing":
        after_path.unlink()
    else:
        rows = _tamper_answer_log(results.read_jsonl(after_path), mismatch)
        after_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with pytest.raises(ValueError):
        judge.run_judge("before", "after", data_dir=directory)


def test_judge_refuses_partial_log_and_paid_host(tmp_path, monkeypatch) -> None:
    directory, _, _ = write_answer_logs(tmp_path, monkeypatch)
    answers.run_answers(
        RunOptions(
            setups=("hybrid-rerank",),
            split="heldout",
            variant="part",
            data_dir=directory,
            limit_questions=1,
        )
    )
    with pytest.raises(ValueError):
        judge.run_judge("before", "part", data_dir=directory)

    monkeypatch.setattr(
        judge,
        "resolve_endpoint",
        lambda job: providers.ModelEndpoint(None, "sk-test", "gpt-4o-mini"),
    )
    with pytest.raises(PaidProviderRefused):
        judge.run_judge("before", "after", data_dir=directory, max_cost=0.0)


def test_judge_refuses_tuning_answer_log_and_allows_passages_chunking_tokenizer_diffs(
    tmp_path, monkeypatch
) -> None:
    from evals.identity import fingerprint

    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    # Tuning answer log must be refused even if renamed to *-answers.jsonl
    after_path = directory / "runs/after-answers.jsonl"
    rows = [json.loads(line) for line in after_path.read_text().splitlines()]
    rows[0]["provenance"]["settings"]["split"] = "tuning"
    fp_tune = fingerprint(rows[0]["provenance"])
    for r in rows:
        r["fingerprint"] = fp_tune
    after_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with pytest.raises(ValueError, match="held-out"):
        judge.run_judge("before", "after", data_dir=directory)

    # Restore heldout split, but differ in passages, chunking, and tokenizer -> allowed
    rows[0]["provenance"]["settings"]["split"] = "heldout"
    rows[0]["provenance"]["settings"]["passages"] = 10
    rows[0]["provenance"]["settings"]["chunking"] = "tokens-384"
    rows[0]["provenance"]["settings"]["tokenizer"] = "normalized"
    fp = fingerprint(rows[0]["provenance"])
    for r in rows:
        r["fingerprint"] = fp
    after_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def handler(_req):
        return httpx.Response(
            200,
            json={
                "id": "j",
                "object": "chat.completion",
                "created": 0,
                "model": judge_ep.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"correct": True, "facts": [True], "declined": False}
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    monkeypatch.setattr(judge, "resolve_endpoint", lambda job: judge_ep)
    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    out = judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    assert out is not None


def test_judge_label_and_agreement_refuse_first_vs_unused_and_work_on_two_unused_runs(
    tmp_path, monkeypatch
) -> None:
    import csv

    from evals.answers import question_selection
    from evals.grading import labels
    from evals.records import Question

    six_questions = [
        Question(f"q-{i}", "basic", "amber", ("doc-a",), "Gold", ("fact",)) for i in range(1, 7)
    ]
    directory, _, judge_ep = write_answer_logs(tmp_path, monkeypatch)
    monkeypatch.setattr(answers, "load_questions", lambda *_a: six_questions)
    monkeypatch.setattr(judge, "load_questions", lambda *_a: six_questions)
    monkeypatch.setattr(labels, "load_questions", lambda *_a: six_questions)
    monkeypatch.setattr(question_selection, "ANSWER_QUESTION_COUNT", 3)

    for variant, q_mode in (("first-q", "first"), ("unused-a", "unused"), ("unused-b", "unused")):
        answers.run_answers(
            RunOptions(
                setups=("hybrid-rerank",),
                split="heldout",
                variant=variant,
                data_dir=directory,
                questions=q_mode,
            )
        )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"correct": True, "facts": [True], "declined": False}
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    monkeypatch.setattr(judge, "resolve_endpoint", lambda job: judge_ep)
    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))

    with pytest.raises(ValueError, match="different question sets"):
        judge.run_judge("first-q", "unused-a", data_dir=directory, limiter=fast_limiter())

    grades_path = judge.run_judge(
        "unused-a", "unused-b", data_dir=directory, limiter=fast_limiter()
    )
    assert grades_path is not None

    csv_path = labels.export_labels("unused-a", "unused-b", data_dir=directory, count=4)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for r in rows:
        r["human_correct"] = "true"
        r["human_declined"] = "false"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    agree_path = labels.compute_agreement("unused-a", "unused-b", data_dir=directory)
    assert json.loads(agree_path.read_text())["count"] == 4
