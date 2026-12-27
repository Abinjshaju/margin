"""Canonical fingerprints shared by index and result completion records."""

import hashlib
import json
from collections.abc import Mapping


def fingerprint(identity: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(dict(identity), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
