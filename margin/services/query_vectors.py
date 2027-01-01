"""Remember the vectors of recent questions, so asking again needs no embedding call."""

from __future__ import annotations

from array import array
from collections import OrderedDict

# 768 floats take 3 KB each here, so a full memory holds about 3 MB.
API_MEMORY = 1000


class QueryVectors:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._vectors: OrderedDict[tuple[str, str], array[float]] = OrderedDict()

    def resize(self, limit: int) -> None:
        self._limit = limit
        self._drop_surplus()

    def get(self, model: str, question: str) -> list[float] | None:
        vector = self._vectors.get((model, question))
        if vector is None:
            return None
        self._vectors.move_to_end((model, question))
        return list(vector)

    def put(self, model: str, question: str, vector: list[float]) -> None:
        self._vectors[model, question] = array("f", vector)
        self._vectors.move_to_end((model, question))
        self._drop_surplus()

    def _drop_surplus(self) -> None:
        while len(self._vectors) > self._limit:
            self._vectors.popitem(last=False)


# Empty unless the API makes room: an evaluation must measure the real cost of every search.
remembered = QueryVectors(limit=0)
