"""Named price table for equivalent paid-API cost estimates."""

from typing import TypedDict


class RolePrice(TypedDict):
    model: str
    source: str
    input_per_1m: float | None
    output_per_1m: float | None
    note: str | None


PRICE_TABLE_DATE = "2026-12-28"

EQUIVALENT_PRICES_USD_PER_1M: dict[str, RolePrice] = {
    "embedding": {
        "model": "text-embedding-3-small",
        "source": "https://developers.openai.com/api/docs/models/text-embedding-3-small",
        "input_per_1m": 0.02,
        "output_per_1m": None,
        "note": None,
    },
    "answer": {
        "model": "gpt-4o-mini",
        "source": "https://developers.openai.com/api/docs/models/gpt-4o-mini",
        "input_per_1m": 0.15,
        "output_per_1m": 0.60,
        "note": "deprecated",
    },
    "judge": {
        "model": "openai/gpt-oss-120b on Groq",
        "source": "https://console.groq.com/docs/model/openai/gpt-oss-120b",
        "input_per_1m": 0.33,
        "output_per_1m": 0.71,
        "note": None,
    },
}


def equivalent_paid_cost(prompt_tokens: int, completion_tokens: int, role: str) -> float | None:
    """Return equivalent USD cost for a role, or None when prices are not set."""
    rates = EQUIVALENT_PRICES_USD_PER_1M.get(role)
    if rates is None or rates["input_per_1m"] is None:
        return None
    if completion_tokens > 0 and rates["output_per_1m"] is None:
        return None
    input_cost = (prompt_tokens / 1_000_000) * rates["input_per_1m"]
    output_rate = rates["output_per_1m"] or 0.0
    output_cost = (completion_tokens / 1_000_000) * output_rate
    return input_cost + output_cost


def format_equivalent_cost(cost: float | None) -> str:
    """Format a USD cost or return 'price not set' when prices are None."""
    return f"${cost:.4f}" if cost is not None else "price not set"
