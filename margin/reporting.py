"""Progress lines that long-running commands pass back to whoever started them."""

from __future__ import annotations

from collections.abc import Callable

ReportFn = Callable[[str], None]


def noop_report(_message: str) -> None:
    pass
