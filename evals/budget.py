"""Refuse paid model hosts without an explicit positive cost allowance."""

import math
from urllib.parse import urlsplit

from margin.services.providers import ModelEndpoint

FREE_HOSTS = {"localhost", "127.0.0.1", "::1", "api.groq.com"}


class PaidProviderRefused(ValueError):
    pass


def check_budget(endpoint: ModelEndpoint, max_cost: float) -> None:
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("max_cost must be finite and nonnegative")
    host = urlsplit(endpoint.base_url).hostname if endpoint.base_url else "api.openai.com"
    if host not in FREE_HOSTS and max_cost == 0:
        raise PaidProviderRefused(f"Paid provider {host or 'unknown host'} refused at max_cost=0")
