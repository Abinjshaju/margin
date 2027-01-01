"""Read the JSON object out of a model's reply, whatever it wrote around it."""

import json
from typing import Any


def first_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object in the reply")
    parsed, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(parsed, dict):
        raise ValueError("The reply's JSON is not an object")
    return parsed
