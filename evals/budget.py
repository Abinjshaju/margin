"""Refuse paid model hosts without an explicit positive cost allowance."""

import math
import os
from urllib.parse import urlsplit

from margin.services.providers import ModelEndpoint

FREE_HOSTS = {"localhost", "127.0.0.1", "::1", "api.groq.com"}


def free_hosts() -> set[str]:
    """Known free hosts, plus own machines listed in MARGIN_FREE_MODEL_HOSTS."""
    listed = os.getenv("MARGIN_FREE_MODEL_HOSTS", "").split(",")
    return FREE_HOSTS | {host.strip().lower() for host in listed if host.strip()}


class PaidProviderRefused(ValueError):
    pass


def check_budget(endpoint: ModelEndpoint, max_cost: float) -> None:
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("max_cost must be finite and nonnegative")
    host = urlsplit(endpoint.base_url).hostname if endpoint.base_url else "api.openai.com"
    if host not in free_hosts() and max_cost == 0:
        raise PaidProviderRefused(f"Paid provider {host or 'unknown host'} refused at max_cost=0")
