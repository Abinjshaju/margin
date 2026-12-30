"""Cut the sample into passages and put them where the run searches them."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from evals.options import RunOptions
from evals.records import Document
from evals.search.store import PassageStore
from margin.scope import SearchScope
from margin.services.chunking import chunk_text
from margin.services.search import SearchIndex
from margin.services.tokens import load_tokenizer

EMBEDDING_TOKEN_LIMIT = 2048


@dataclass
class BuiltIndex:
    index: SearchIndex
    scope: SearchScope
    chunk_count: int
    over_limit_chunks: int | None


def token_counter() -> Callable[[str], int]:
    tokenizer = load_tokenizer()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) + 2


async def build_index(
    documents: Iterable[Document],
    options: RunOptions,
    model: str,
    store: PassageStore,
    count_tokens: Callable[[str], int] | None,
) -> BuiltIndex:
    """Store every document; one that the store already holds is not embedded or stored again."""
    prefix = "search_document: " if model.split(":", 1)[0] == "nomic-embed-text" else ""
    count, over = 0, 0
    for document in documents:
        pages = chunk_text(document.text, 1, options.chunking)
        if not pages:
            continue
        count += len(pages)
        if count_tokens:
            over += sum(
                count_tokens(prefix + page["text"]) > EMBEDDING_TOKEN_LIMIT for page in pages
            )
        await store.add(document, pages)
    index = await store.finish(count)
    return BuiltIndex(index, store.scope, count, over if count_tokens else None)
