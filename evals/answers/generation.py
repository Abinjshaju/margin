"""Two-phase held-out answer generation."""

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from evals import results
from evals.answers.citations import extract_citations
from evals.answers.question_selection import select_balanced_questions
from evals.answers.summary import summarize_answers
from evals.budget import check_budget
from evals.dataset.loading import iter_documents, load_questions
from evals.dataset.manifest import load_manifest
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.provenance import provenance, provider_dir, provider_fingerprint, require_clean_checkout
from evals.records import Question
from evals.search.embed_cache import EmbeddingCache, ModelUnavailable, model_call
from evals.search.indexing import BuiltIndex, IndexBuild, build_index
from evals.search.preparation import build_index_identity, checked_counter, validate_sample
from evals.search.scoring import validate_reranking
from margin.services.generation import (
    GeneratedAnswer,
    build_grounded_messages,
    generate_answer_details,
    get_prompt_token_budget,
    prompt_fits_budget,
)
from margin.services.planning import (
    PlanningUnavailableError,
    UnusablePlanError,
    request_search_plan,
)
from margin.services.providers import ModelEndpoint, resolve_endpoint
from margin.services.records import Candidate
from margin.services.search import expand_matches, search, search_in_steps
from margin.services.tokens import count_tokens

logger = logging.getLogger(__name__)

CONTEXT_LIMIT = 16384
ANSWER_TOKEN_RESERVE = 2048


@dataclass(frozen=True)
class PreparedAnswers:
    questions: list[Question]
    embed_endpoint: ModelEndpoint
    chat_endpoint: ModelEndpoint
    log: results.RunLog
    index_identity: dict[str, Any]
    stem: str
    prompt_budget: int | None = None


def prompt_template_hash() -> str:
    """Hash built chat messages for a fixed example so any prompt change alters identity."""
    example: Candidate = {
        "document": "example.pdf",
        "document_id": "doc-1",
        "page": 1,
        "chunk_id": 0,
        "score": 1.0,
        "text": "Example evidence.",
    }
    messages, _ = build_grounded_messages("Example question?", [example])
    payload = json.dumps(messages, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prepare_answers(options: RunOptions) -> PreparedAnswers:
    commit = require_clean_checkout()
    embed_ep = resolve_endpoint("embedding")
    chat_ep = resolve_endpoint("chat")
    check_budget(embed_ep, options.max_cost)
    check_budget(chat_ep, options.max_cost)
    description = load_manifest()
    text_hash = validate_sample(options.data_dir)
    pool = load_questions(options.data_dir, options.split)
    questions = select_balanced_questions(pool)[: options.limit_questions]
    if not questions:
        raise ValueError(f"No {options.split} questions selected")
    prompt_budget = get_prompt_token_budget() if options.expand else None
    settings = {**options.settings(), "context_limit": CONTEXT_LIMIT, "passages": options.passages}
    if prompt_budget is not None:
        settings["prompt_tokens"] = prompt_budget
    if options.steps:
        effort = os.getenv("MARGIN_PLAN_REASONING_EFFORT")
        if effort:
            settings["plan_reasoning_effort"] = effort
    identity = provenance(
        commit, description.revision, description.sample_ids_sha256, embed_ep, settings
    )
    identity["sample_text_hash"] = text_hash
    identity["context_limit"] = CONTEXT_LIMIT
    identity["prompt_sha256"] = prompt_template_hash()
    identity["models"]["chat"] = chat_ep.model
    identity["chat_provider_fingerprint"] = provider_fingerprint(chat_ep.base_url)
    split_tag = "-tuning" if options.split == "tuning" else ""
    stem = f"{options.variant}{split_tag}-answers" + ("-partial" if options.partial else "")
    log = results.RunLog(options.data_dir / "runs" / f"{stem}.jsonl", identity)
    idx_identity = build_index_identity(commit, embed_ep.model, options.chunking, text_hash)
    return PreparedAnswers(questions, embed_ep, chat_ep, log, idx_identity, stem, prompt_budget)


async def _get_or_create_plan(
    question: Question,
    options: RunOptions,
    index_count: int,
    saved_plans: dict[str, tuple[list[str], bool]],
    log: results.RunLog,
) -> tuple[list[str], bool]:
    if not options.steps or index_count == 0:
        return [], False
    if question.id in saved_plans:
        return saved_plans[question.id]

    plan_failed = False
    try:
        planned_queries = await request_search_plan(question.text)
    except PlanningUnavailableError as error:
        raise ModelUnavailable("Model service unavailable; this run can be resumed") from error
    except UnusablePlanError as error:
        logger.warning("Unusable search plan for %s: %s", question.id, type(error).__name__)
        planned_queries = []
        plan_failed = True

    log.append(
        {
            "kind": "plan",
            "question_id": question.id,
            "planned_queries": planned_queries,
            "plan_failed": plan_failed,
        }
    )
    saved_plans[question.id] = (planned_queries, plan_failed)
    return planned_queries, plan_failed


async def _embed_queries(
    queries: list[str],
    index_count: int,
    embed_ep: ModelEndpoint,
    cache: EmbeddingCache,
    max_cost: float,
) -> dict[str, list[float]]:
    if index_count == 0:
        return {}
    embedded = await cache.embed(queries, "query", embed_ep, max_cost)
    return dict(zip(queries, embedded, strict=True))


async def _retrieve_one_question(
    question: Question,
    options: RunOptions,
    built: BuiltIndex,
    embed_ep: ModelEndpoint,
    cache: EmbeddingCache,
    saved_plans: dict[str, tuple[list[str], bool]],
    log: results.RunLog,
    prompt_budget: int | None,
) -> list[Candidate]:
    index_count = built.index.count()
    planned_queries, plan_failed = await _get_or_create_plan(
        question, options, index_count, saved_plans, log
    )
    vectors = await _embed_queries(
        [question.text, *planned_queries], index_count, embed_ep, cache, options.max_cost
    )
    search_k = options.retrieval_config.candidate_k if options.expand else options.passages
    if options.steps and planned_queries:
        result = await search_in_steps(
            question.text,
            planned_queries,
            search_k,
            None,
            options.retrieval_config,
            built.index,
            query_vectors=vectors,
        )
    else:
        result = await search(
            question.text,
            search_k,
            None,
            options.retrieval_config,
            built.index,
            vectors.get(question.text),
        )
    validate_reranking(result, "hybrid-rerank")
    items = result.items
    if options.expand:
        assert prompt_budget is not None
        items = expand_matches(
            items,
            built.index,
            fits=partial(prompt_fits_budget, question.text, max_tokens=prompt_budget),
            max_matches=options.passages,
        )
    row: dict[str, Any] = {
        "kind": "retrieval",
        "question_id": question.id,
        "type": question.type,
        "chunks": [dict(item) for item in items],
    }
    if options.steps:
        row["planned_queries"] = planned_queries
        row["plan_failed"] = plan_failed
    log.append(row)
    return items


async def _retrieve_phase(
    options: RunOptions,
    questions: list[Question],
    built: BuiltIndex,
    embed_ep: ModelEndpoint,
    cache: EmbeddingCache,
    log: results.RunLog,
    prompt_budget: int | None = None,
) -> dict[str, list[Candidate]]:
    retrieved: dict[str, list[Candidate]] = {
        row["question_id"]: row["chunks"] for row in log.rows if row["kind"] == "retrieval"
    }
    saved_plans: dict[str, tuple[list[str], bool]] = {
        row["question_id"]: (list(row["planned_queries"]), bool(row.get("plan_failed", False)))
        for row in log.rows
        if row["kind"] == "plan"
    }
    budget = (
        prompt_budget
        if prompt_budget is not None
        else (get_prompt_token_budget() if options.expand else None)
    )
    for question in questions:
        if question.id in retrieved:
            continue
        retrieved[question.id] = await _retrieve_one_question(
            question, options, built, embed_ep, cache, saved_plans, log, budget
        )
    return retrieved


def _check_prompt_budget(question: Question, context: list[Candidate]) -> None:
    if not context:
        return
    messages, _ = build_grounded_messages(question.text, context)
    estimated = sum(
        count_tokens(msg["content"]) for msg in messages if isinstance(msg["content"], str)
    )
    if estimated + ANSWER_TOKEN_RESERVE > CONTEXT_LIMIT:
        raise InvalidRun(f"Estimated prompt plus reserve exceeds context limit on {question.id}")


def _validate_generated(question: Question, generated: GeneratedAnswer) -> None:
    if generated.prompt_tokens is None or generated.completion_tokens is None:
        raise InvalidRun(f"Answer generation missing token usage on {question.id}")
    if (
        generated.prompt_tokens + generated.completion_tokens >= CONTEXT_LIMIT
        or generated.finish_reason == "length"
    ):
        raise InvalidRun(
            f"Answer generation exceeded context limit or hit length stop on {question.id}"
        )


def _answer_row(
    question: Question,
    context: list[Candidate],
    generated: GeneratedAnswer,
    elapsed: float,
    model: str,
) -> dict[str, Any]:
    valid, invalid = extract_citations(generated.text, len(context))
    expected = set(question.expected_doc_ids)
    return {
        "kind": "answer",
        "question_id": question.id,
        "type": question.type,
        "answer": generated.text,
        "failed": not generated.text.strip(),
        "retrieved_chunks": [
            {
                "document_id": item["document_id"],
                "chunk_id": item["chunk_id"],
                "text": item["text"],
            }
            for item in context
        ],
        "cited_sources": valid + invalid,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "cited_expected": [context[n - 1]["document_id"] in expected for n in valid],
        "prompt_tokens": generated.prompt_tokens,
        "completion_tokens": generated.completion_tokens,
        "finish_reason": generated.finish_reason,
        "seconds": elapsed,
        "model": model,
    }


async def _generate_phase(
    questions: list[Question],
    retrieved: dict[str, list[Candidate]],
    chat_ep: ModelEndpoint,
    max_cost: float,
    log: results.RunLog,
) -> None:
    answered = {row["question_id"] for row in log.rows if row["kind"] == "answer"}
    for question in questions:
        if question.id in answered:
            continue
        check_budget(chat_ep, max_cost)
        context = retrieved[question.id]
        _check_prompt_budget(question, context)
        started = perf_counter()
        generated = await model_call(partial(generate_answer_details, question.text, context))
        elapsed = perf_counter() - started
        _validate_generated(question, generated)
        log.append(_answer_row(question, context, generated, elapsed, chat_ep.model))


async def _run_answers(options: RunOptions) -> Path:
    prepared = _prepare_answers(options)
    documents = iter_documents(options.data_dir)
    cache_path = (
        provider_dir(options.data_dir, prepared.embed_endpoint.base_url) / "embeddings.sqlite3"
    )
    try:
        with EmbeddingCache(cache_path) as cache:
            build = IndexBuild(
                options,
                prepared.embed_endpoint,
                cache,
                prepared.index_identity,
                checked_counter(),
            )
            built = await build_index(documents, build)
            retrieved = await _retrieve_phase(
                options,
                prepared.questions,
                built,
                prepared.embed_endpoint,
                cache,
                prepared.log,
                prepared.prompt_budget,
            )
        await _generate_phase(
            prepared.questions, retrieved, prepared.chat_endpoint, options.max_cost, prepared.log
        )
    except InvalidRun as error:
        prepared.log.invalidate(str(error))
        raise
    prepared.log.append({"kind": "status", "status": "partial" if options.partial else "complete"})
    summary = summarize_answers(prepared.log)
    target = options.data_dir / "runs" if options.partial else results.RESULTS_DIR
    return results.write_summary(target / f"{prepared.stem}.json", summary)


def run_answers(options: RunOptions) -> Path:
    return asyncio.run(_run_answers(options))
