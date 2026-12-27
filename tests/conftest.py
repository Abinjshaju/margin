from collections.abc import Iterator

import pytest

from margin.services.search.bm25_cache import clear_bm25_cache


@pytest.fixture(autouse=True)
def reset_bm25_cache() -> Iterator[None]:
    clear_bm25_cache()
    yield
    clear_bm25_cache()
