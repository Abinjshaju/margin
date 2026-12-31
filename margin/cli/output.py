"""What the command line prints while it works."""

from __future__ import annotations

import sys


def stderr_report(message: str) -> None:
    print(message, file=sys.stderr)
