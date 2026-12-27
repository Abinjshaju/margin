"""Blinded, rate-limited answer judging with resumable JSONL logs."""

import asyncio
import hashlib
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from evals import results
from evals.budget import check_budget
from evals.config import DEFAULT_SEED
from evals.dataset import load_questions
from evals.download import DEFAULT_DATA_DIR
from evals.embed_cache import ModelUnavailable
from evals.grade_summary import summarize_grades
from evals.grading_prompt import Grade, build_judge_messages, judge_prompt_hash, parse_grade
from evals.rate_limits import RateLimiter, RateLimitStop, RequestTooLargeError
from evals.records import Question
from margin.services.providers import ModelEndpoint, get_client, resolve_endpoint

REASONING_TOKEN_RESERVE = 1500


@dataclass(frozen=True)
class LoadedAnswers:
    variant: str
    fingerprint: str
    provenance: dict[str, Any]
    rows: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class BlindedItem:
    answer_id: str
    variant: str
    question: Question
    answer_row: dict[str, Any]


@dataclass(frozen=True)
class JudgeCallResult:
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    attempts: int
    malformed_api: bool = False


@dataclass(frozen=True)
class GradingOutcome:
    grade: Grade | None
    failure_reason: str | None
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    attempts: int


def _load_finished_answers(data_dir: Path, variant: str) -> LoadedAnswers:
    path = data_dir / "runs" / f"{variant}-answers.jsonl"
    if not path.exists():
        raise ValueError(f"Answer log not found for variant {variant}: {path}")
    records = results.read_jsonl(path)
    if not records:
        raise ValueError(f"Answer log is empty for variant {variant}")
    statuses = [row.get("status") for row in records if row.get("kind") == "status"]
    if not statuses or statuses[-1] != "complete":
        raise ValueError(f"Answer log for {variant} is not complete (status: {statuses})")
    prov = records[0]["provenance"]
    rows = {row["question_id"]: row for row in records if row.get("kind") == "answer"}
    return LoadedAnswers(variant, records[0]["fingerprint"], prov, rows)


def _validate_pair(before: LoadedAnswers, after: LoadedAnswers) -> None:
    if before.rows.keys() != after.rows.keys():
        raise ValueError("Answer logs contain different question sets")
    b_prov, a_prov = before.provenance, after.provenance
    for key in (
        "dataset_revision",
        "sample_hash",
        "sample_text_hash",
        "prompt_sha256",
        "context_limit",
    ):
        if b_prov.get(key) != a_prov.get(key):
            raise ValueError(f"Answer logs differ on {key}")
    for model_key in ("chat", "embedding"):
        if b_prov.get("models", {}).get(model_key) != a_prov.get("models", {}).get(model_key):
            raise ValueError(f"Answer logs used different {model_key} models")


def _blinded_items(
    before: LoadedAnswers, after: LoadedAnswers, questions: dict[str, Question]
) -> list[BlindedItem]:
    rng = random.Random(DEFAULT_SEED)
    items: list[BlindedItem] = []
    for loaded in (before, after):
        for qid in sorted(loaded.rows):
            if qid not in questions:
                raise ValueError(f"Question {qid} missing from held-out set")
            answer_id = f"{rng.getrandbits(64):016x}"
            items.append(BlindedItem(answer_id, loaded.variant, questions[qid], loaded.rows[qid]))
    rng.shuffle(items)
    return items


def _is_json_validate_failed(exc: APIStatusError) -> bool:
    if exc.status_code != 400 or not isinstance(exc.body, dict):
        return False
    err = exc.body.get("error")
    code = err.get("code") if isinstance(err, dict) else exc.body.get("code")
    return code == "json_validate_failed"


def _record_request(limiter: RateLimiter, log: results.RunLog, tokens: int, outcome: str) -> None:
    limiter.record(tokens)
    log.append(
        {
            "kind": "request",
            "utc_day": limiter.current_day(),
            "tokens": tokens,
            "outcome": outcome,
        }
    )


async def _call_judge(
    endpoint: ModelEndpoint,
    item: BlindedItem,
    limiter: RateLimiter,
    log: results.RunLog,
    remaining: int,
) -> JudgeCallResult:
    messages = build_judge_messages(
        item.question.text,
        item.question.gold_answer,
        item.question.answer_facts,
        item.answer_row["answer"],
    )
    est_tokens = sum(len(str(m["content"])) // 4 for m in messages) + REASONING_TOKEN_RESERVE
    client = get_client(endpoint).with_options(max_retries=0)
    attempts = 0
    while True:
        await limiter.before_request(est_tokens, remaining)
        attempts += 1
        try:
            response = await client.chat.completions.create(
                model=endpoint.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
        except RateLimitError as exc:
            _record_request(limiter, log, 0, "rate_limited")
            retry_after = exc.response.headers.get("retry-after") if exc.response else None
            await limiter.handle_429(retry_after, remaining)
            continue
        except APIStatusError as exc:
            if _is_json_validate_failed(exc):
                _record_request(limiter, log, est_tokens, "malformed")
                return JudgeCallResult("", est_tokens, 0, attempts, malformed_api=True)
            _record_request(limiter, log, est_tokens, "error")
            raise ModelUnavailable("Model service unavailable; this run can be resumed") from None
        except (APIConnectionError, APITimeoutError):
            _record_request(limiter, log, est_tokens, "error")
            raise ModelUnavailable("Model service unavailable; this run can be resumed") from None
        usage = getattr(response, "usage", None)
        raw_p = getattr(usage, "prompt_tokens", None) if usage else None
        raw_c = getattr(usage, "completion_tokens", None) if usage else None
        p_tok = int(raw_p) if raw_p is not None else est_tokens
        c_tok = int(raw_c) if raw_c is not None else 0
        raw = response.choices[0].message.content or ""
        return JudgeCallResult(raw, p_tok, c_tok, attempts)


async def _run_grading_attempts(
    endpoint: ModelEndpoint,
    item: BlindedItem,
    limiter: RateLimiter,
    log: results.RunLog,
    remaining: int,
) -> GradingOutcome:
    total_prompt, total_completion, total_attempts = 0, 0, 0
    raw = ""
    for _ in range(2):
        try:
            call = await _call_judge(endpoint, item, limiter, log, remaining)
        except RequestTooLargeError:
            return GradingOutcome(
                None, "too_large", raw, total_prompt, total_completion, total_attempts
            )
        total_prompt += call.prompt_tokens
        total_completion += call.completion_tokens
        total_attempts += call.attempts
        raw = call.raw_output
        if call.malformed_api:
            continue
        try:
            parsed = parse_grade(raw, len(item.question.answer_facts))
        except ValueError:
            _record_request(limiter, log, call.prompt_tokens + call.completion_tokens, "malformed")
            continue
        _record_request(limiter, log, call.prompt_tokens + call.completion_tokens, "ok")
        return GradingOutcome(parsed, None, raw, total_prompt, total_completion, total_attempts)
    return GradingOutcome(None, "malformed", raw, total_prompt, total_completion, total_attempts)


async def _grade_item(
    endpoint: ModelEndpoint,
    item: BlindedItem,
    limiter: RateLimiter,
    log: results.RunLog,
    remaining: int,
) -> dict[str, Any]:
    is_empty = item.answer_row.get("failed") or not str(item.answer_row.get("answer", "")).strip()
    elapsed = 0.0
    if is_empty:
        outcome = GradingOutcome(
            Grade(correct=False, completeness=0.0, declined=False), None, "", 0, 0, 0
        )
    else:
        started = perf_counter()
        outcome = await _run_grading_attempts(endpoint, item, limiter, log, remaining)
        elapsed = perf_counter() - started
    return {
        "kind": "grade",
        "answer_id": item.answer_id,
        "variant": item.variant,
        "question_id": item.question.id,
        "type": item.question.type,
        "grade": asdict(outcome.grade) if outcome.grade is not None else None,
        "failed": outcome.grade is None,
        "failure_reason": outcome.failure_reason,
        "raw_output": outcome.raw_output,
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "attempts": outcome.attempts,
        "seconds": elapsed,
        "utc_day": limiter.current_day(),
        "model": endpoint.model,
    }


async def _run_judge(
    before: str,
    after: str,
    data_dir: Path,
    max_cost: float,
    limiter: RateLimiter,
) -> Path | None:
    b_ans = _load_finished_answers(data_dir, before)
    a_ans = _load_finished_answers(data_dir, after)
    _validate_pair(b_ans, a_ans)
    endpoint = resolve_endpoint("judge")
    check_budget(endpoint, max_cost)
    questions = {q.id: q for q in load_questions(data_dir, "heldout")}
    items = _blinded_items(b_ans, a_ans, questions)
    identity = {
        "before_variant": before,
        "after_variant": after,
        "before_fingerprint": b_ans.fingerprint,
        "after_fingerprint": a_ans.fingerprint,
        "judge_model": endpoint.model,
        "judge_provider_fingerprint": hashlib.sha256(
            (endpoint.base_url or "openai").encode()
        ).hexdigest(),
        "judge_prompt_sha256": judge_prompt_hash(),
        "seed": DEFAULT_SEED,
    }
    log = results.RunLog(data_dir / "runs" / f"{before}-vs-{after}-grades.jsonl", identity)
    limiter.restore_from_rows(log.rows)
    done = {(row["variant"], row["question_id"]) for row in log.rows if row["kind"] == "grade"}
    pending = [item for item in items if (item.variant, item.question.id) not in done]
    try:
        for idx, item in enumerate(pending):
            row = await _grade_item(endpoint, item, limiter, log, len(pending) - idx)
            log.append(row)
    except RateLimitStop as stop:
        print(str(stop))
        return None
    log.append({"kind": "status", "status": "complete"})
    summary = summarize_grades(log.rows, before, after, identity, "complete")
    return results.write_summary(results.RESULTS_DIR / f"{before}-vs-{after}-grades.json", summary)


def run_judge(
    before: str,
    after: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    max_cost: float = 0.0,
    limiter: RateLimiter | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Path | None:
    active_limiter = limiter or RateLimiter(clock=clock, sleep=sleep)
    return asyncio.run(_run_judge(before, after, data_dir, max_cost, active_limiter))
