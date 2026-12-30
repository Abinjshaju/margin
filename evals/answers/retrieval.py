"""Retrieval and optional planning/expansion phase for evaluation answer generation."""

import logging
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from evals import results
from evals.options import RunOptions
from evals.records import Question
from evals.search.embed_cache import EmbeddingCache, ModelUnavailable
from evals.search.indexing import BuiltIndex
from evals.search.remembering import EVAL_SCOPE
from evals.search.scoring import validate_reranking
from margin.services.generation import prompt_fits_budget
from margin.services.planning import (
    PlanningUnavailableError,
    UnusablePlanError,
    request_search_plan,
)
from margin.services.providers import ModelEndpoint
from margin.services.records import Candidate
from margin.services.search import expand_matches, search, search_in_steps

logger = logging.getLogger(__name__)

PlanFn = Callable[[str], Awaitable[list[str]]]


async def _get_or_create_plan(
    question: Question,
    options: RunOptions,
    index_count: int,
    saved_plans: dict[str, tuple[list[str], bool]],
    log: results.RunLog,
    plan_fn: PlanFn,
) -> tuple[list[str], bool]:
    if not options.steps or index_count == 0:
        return [], False
    if question.id in saved_plans:
        return saved_plans[question.id]

    plan_failed = False
    try:
        planned_queries = await plan_fn(question.text)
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
    has_passages: bool,
    embed_ep: ModelEndpoint,
    cache: EmbeddingCache,
    max_cost: float,
) -> dict[str, list[float]]:
    if not has_passages:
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
    plan_fn: PlanFn,
) -> list[Candidate]:
    has_passages = await built.index.has_passages(EVAL_SCOPE)
    planned_queries, plan_failed = await _get_or_create_plan(
        question, options, 1 if has_passages else 0, saved_plans, log, plan_fn
    )
    vectors = await _embed_queries(
        [question.text, *planned_queries], has_passages, embed_ep, cache, options.max_cost
    )
    search_k = options.retrieval_config.candidate_k if options.expand else options.passages
    if options.steps and planned_queries:
        result = await search_in_steps(
            question.text,
            planned_queries,
            search_k,
            EVAL_SCOPE,
            options.retrieval_config,
            built.index,
            query_vectors=vectors,
        )
    else:
        result = await search(
            question.text,
            search_k,
            EVAL_SCOPE,
            options.retrieval_config,
            built.index,
            vectors.get(question.text),
        )
    validate_reranking(result, "hybrid-rerank")
    items = result.items
    if options.expand:
        assert prompt_budget is not None
        items = await expand_matches(
            items,
            EVAL_SCOPE,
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


async def retrieve_phase(
    options: RunOptions,
    questions: list[Question],
    built: BuiltIndex,
    embed_ep: ModelEndpoint,
    cache: EmbeddingCache,
    log: results.RunLog,
    prompt_budget: int | None,
    *,
    plan_fn: PlanFn = request_search_plan,
) -> dict[str, list[Candidate]]:
    """Retrieve (and optionally plan/expand) context for each question, reusing logged rows."""
    retrieved: dict[str, list[Candidate]] = {
        row["question_id"]: row["chunks"] for row in log.rows if row["kind"] == "retrieval"
    }
    saved_plans: dict[str, tuple[list[str], bool]] = {
        row["question_id"]: (list(row["planned_queries"]), bool(row.get("plan_failed", False)))
        for row in log.rows
        if row["kind"] == "plan"
    }
    for question in questions:
        if question.id in retrieved:
            continue
        retrieved[question.id] = await _retrieve_one_question(
            question,
            options,
            built,
            embed_ep,
            cache,
            saved_plans,
            log,
            prompt_budget,
            plan_fn,
        )
    return retrieved
