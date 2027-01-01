"""Plan short follow-up search queries with one bounded chat call."""

import asyncio
import json
import logging
import os
from typing import Any

from margin.services.providers import chat_settings, get_breaker, get_client, resolve_endpoint

logger = logging.getLogger(__name__)

PLAN_TIMEOUT_SECONDS = 10.0
PLAN_MAX_OUTPUT_TOKENS = 400
MAX_PLANNED_QUERIES = 4
MAX_QUERY_CHARS = 300

PLANNING_SYSTEM_PROMPT = (
    "You turn a question into search queries for a company's documents (tickets, chats, emails, "
    'pull requests, wiki pages). Reply with JSON only: {"queries": ["..."]}. Give 2 to 4 short '
    "queries. If the question has several parts, give each part its own query. Otherwise rephrase "
    "it with the words the documents would probably use: product terms, technical names and "
    "synonyms. Keep names, dates and numbers. Do not answer the question."
)


class PlanningUnavailableError(RuntimeError):
    """Raised when the chat endpoint is missing, fails, or times out during planning."""


class UnusablePlanError(RuntimeError):
    """Raised when the model reply is not valid JSON or yields no usable queries."""


def _extract_first_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object in planning reply")
    parsed, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(parsed, dict):
        raise ValueError("Planning reply JSON is not an object")
    return parsed


def _parse_planned_queries(raw_text: str, question: str) -> list[str]:
    payload = _extract_first_json_object(raw_text)
    raw_queries = payload.get("queries")
    if not isinstance(raw_queries, list):
        raise ValueError("Planning reply missing 'queries' list")

    normalized_question = question.strip().casefold()
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_queries:
        if not isinstance(item, str):
            continue
        query = item.strip()[:MAX_QUERY_CHARS].strip()
        if not query:
            continue
        key = query.casefold()
        if key == normalized_question or key in seen:
            continue
        seen.add(key)
        cleaned.append(query)
        if len(cleaned) >= MAX_PLANNED_QUERIES:
            break
    if not cleaned:
        raise ValueError("Planning reply produced no usable queries")
    return cleaned


async def request_search_plan(question: str) -> list[str]:
    """Request up to 4 search queries; distinguish provider outages from unusable replies."""
    try:
        endpoint = resolve_endpoint("chat")
        # Planning only reads the breaker: its short time limit says little about the model.
        if get_breaker(endpoint).is_open:
            raise PlanningUnavailableError("Search planning unavailable: the chat model is down")
        client = get_client(endpoint)
        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            **chat_settings(
                endpoint.model,
                temperature=0,
                max_output_tokens=PLAN_MAX_OUTPUT_TOKENS,
                reasoning_effort=os.getenv("MARGIN_PLAN_REASONING_EFFORT"),
            ),
            "seed": 1,
            "timeout": PLAN_TIMEOUT_SECONDS,
            "messages": [
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        }
        response = await asyncio.wait_for(
            client.chat.completions.create(**kwargs),
            timeout=PLAN_TIMEOUT_SECONDS,
        )
    except PlanningUnavailableError:
        raise
    except Exception as exc:
        raise PlanningUnavailableError(
            f"Search planning unavailable: {type(exc).__name__}"
        ) from exc

    try:
        content = response.choices[0].message.content or ""
        return _parse_planned_queries(content, question)
    except Exception as exc:
        raise UnusablePlanError(f"Unusable search plan: {type(exc).__name__}") from exc


async def plan_searches(question: str) -> list[str]:
    """Return up to 4 search queries for a question, or [] on any planning failure."""
    try:
        return await request_search_plan(question)
    except (PlanningUnavailableError, UnusablePlanError) as exc:
        logger.warning("Search planning failed, searching once: %s", exc)
        return []
