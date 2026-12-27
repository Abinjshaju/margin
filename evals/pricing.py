"""Named price table for equivalent paid-API cost estimates."""

from typing import TypedDict


class RolePrice(TypedDict):
    input_per_1m: float | None
    output_per_1m: float | None


# Controller fills in prices, source date, and rates before final publication.
PRICE_TABLE_NAME = "OpenAI API pricing"
PRICE_TABLE_SOURCE = "https://openai.com/api/pricing/"
PRICE_TABLE_DATE: str | None = None

EQUIVALENT_PRICES_USD_PER_1M: dict[str, RolePrice] = {
    "embedding": {"input_per_1m": None, "output_per_1m": None},
    "answer": {"input_per_1m": None, "output_per_1m": None},
    "judge": {"input_per_1m": None, "output_per_1m": None},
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
