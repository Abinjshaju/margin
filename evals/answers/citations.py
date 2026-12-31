"""Parse inline [1] and [1, 2] citations against retrieved source counts."""

import re

_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(text: str, source_count: int) -> tuple[list[int], list[int]]:
    """Parse [1] and [1, 2] citations into unique valid and out-of-range source numbers."""
    cited: list[int] = []
    seen: set[int] = set()
    for group in _CITATION_GROUP.findall(text):
        for raw in group.split(","):
            number = int(raw.strip())
            if number not in seen:
                seen.add(number)
                cited.append(number)
    valid = [number for number in cited if 1 <= number <= source_count]
    invalid = [number for number in cited if number < 1 or number > source_count]
    return valid, invalid
