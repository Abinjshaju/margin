"""Quality and independent timing passes over one prepared evaluation index."""

from dataclasses import dataclass
from statistics import quantiles
from typing import Any

from evals.budget import check_budget
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.records import Question
from evals.results import RunLog, summarize
from evals.search.embed_cache import EmbeddingCache, model_call
from evals.search.indexing import BuiltIndex
from evals.search.remembering import RememberingIndex
from evals.search.scoring import score_question, validate_reranking
from evals.setups import configured_setups
from margin.services.providers import ModelEndpoint
from margin.services.search import SearchResult, search


@dataclass
class Execution:
    built: BuiltIndex
    questions: list[Question]
    options: RunOptions
    endpoint: ModelEndpoint
    cache: EmbeddingCache
    log: RunLog


async def _quality(context: Execution) -> None:
    setups = configured_setups(context.options.retrieval_config)
    remembered = RememberingIndex(context.built.index)
    scope = context.built.scope
    for question in context.questions:
        if not question.expected_doc_ids:
            continue
        remembered.begin_question()
        vector = None
        for name in context.options.setups:
            if (question.id, name) in context.log.finished:
                continue
            if setups[name].dense and vector is None and await remembered.has_passages(scope):
                vector = (
                    await context.cache.embed(
                        [question.text], "query", context.endpoint, context.options.max_cost
                    )
                )[0]
            result = await search(question.text, 25, scope, setups[name], remembered, vector)
            context.log.append(score_question(question, name, result))


async def _timed_search(context: Execution, question: Question) -> SearchResult:
    check_budget(context.endpoint, context.options.max_cost)
    result = await model_call(
        lambda: search(
            question.text,
            25,
            context.built.scope,
            configured_setups(context.options.retrieval_config)["hybrid-rerank"],
            context.built.index,
        )
    )
    validate_reranking(result, "hybrid-rerank")
    return result


def _speed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stages = {}
    for stage in rows[0]["timings_ms"]:
        values = [row["timings_ms"][stage] for row in rows]
        percentiles = (
            quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
        )
        stages[stage] = {"p50": percentiles[49], "p95": percentiles[94]}
    return {
        "question_count": len(rows),
        "warmup_questions": 1,
        "cached": False,
        "stages_ms": stages,
    }


async def _speed(context: Execution) -> dict[str, Any]:
    questions = context.questions[:30]
    rows = [row for row in context.log.rows if row["kind"] == "speed"]
    finished = {row["question_id"] for row in rows}
    remaining = [question for question in questions if question.id not in finished]
    if remaining:
        await _timed_search(context, questions[0])
        for question in remaining:
            result = await _timed_search(context, question)
            row = {"kind": "speed", "question_id": question.id, "timings_ms": result.timings_ms}
            context.log.append(row)
            rows.append(row)
    return _speed_summary(rows)


async def execute(context: Execution) -> dict[str, Any]:
    try:
        await _quality(context)
        speed = await _speed(context)
    except InvalidRun as error:
        context.log.invalidate(str(error))
        raise
    context.log.append(
        {"kind": "status", "status": "partial" if context.options.partial else "complete"}
    )
    return summarize(
        context.log,
        {
            "chunk_count": context.built.chunk_count,
            "over_limit_chunks": context.built.over_limit_chunks,
        },
        speed,
        sum(not question.expected_doc_ids for question in context.questions),
    )
