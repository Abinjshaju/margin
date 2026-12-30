from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace

from evals.options import RunOptions
from evals.provenance import provider_dir, provider_fingerprint
from evals.records import Document
from evals.search import embed_cache, indexing, preparation
from evals.search.library import library_name
from evals.search.store import MemoryStore
from margin.services import providers


def test_embed_texts_uses_explicit_endpoint_without_re_resolving(monkeypatch) -> None:
    called_with: list[tuple[str | None, str]] = []

    class FakeEmbeddings:
        async def create(self, *, model: str, input: list[str], dimensions: object):
            del model, dimensions
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 2.0]) for _ in input])

    def fake_get_client(ep: providers.ModelEndpoint):
        called_with.append((ep.base_url, ep.model))
        return SimpleNamespace(embeddings=FakeEmbeddings())

    monkeypatch.setattr(providers, "get_client", fake_get_client)
    monkeypatch.setattr(
        providers,
        "resolve_endpoint",
        lambda job: (_ for _ in ()).throw(AssertionError("must not re-resolve endpoint")),
    )

    checked = providers.ModelEndpoint("http://127.0.0.1:11435/v1", "ollama", "nomic-embed-text")
    vectors = asyncio.run(providers.embed_texts(["hello"], "document", endpoint=checked))
    assert vectors == [[1.0, 2.0]]
    assert called_with == [("http://127.0.0.1:11435/v1", "nomic-embed-text")]


def test_two_servers_with_same_model_share_nothing_and_moved_cache_reuses(
    tmp_path: Path, monkeypatch
) -> None:
    ep_a = providers.ModelEndpoint("http://localhost:11434/v1", "ollama", "nomic-embed-text")
    ep_b = providers.ModelEndpoint("http://localhost:11435/v1", "ollama", "nomic-embed-text")
    dir_a = provider_dir(tmp_path, ep_a.base_url)
    dir_b = provider_dir(tmp_path, ep_b.base_url)
    assert dir_a != dir_b
    assert dir_a == tmp_path / "providers" / provider_fingerprint(ep_a.base_url)[:16]

    calls: list[str | None] = []

    async def fake_embed(texts: list[str], *, kind: str, endpoint=None):
        del kind
        assert endpoint is not None
        calls.append(endpoint.base_url)
        if endpoint.base_url == ep_a.base_url:
            return [[1.0, 0.0] if "Alpha" in t else [0.0, 1.0] for t in texts]
        return [[0.0, 1.0] if "Alpha" in t else [1.0, 0.0] for t in texts]

    monkeypatch.setattr(embed_cache, "embed_texts", fake_embed)

    docs = [
        Document("doc-1", "slack", "Title 1", "Alpha text"),
        Document("doc-2", "slack", "Title 2", "Beta text"),
    ]
    opts = RunOptions(setups=("dense",), split="tuning", variant="v1", data_dir=tmp_path)

    def build(endpoint: providers.ModelEndpoint, cache: embed_cache.EmbeddingCache):
        store = MemoryStore(cache.document_embedder(endpoint, opts.max_cost))
        return asyncio.run(indexing.build_index(docs, opts, endpoint.model, store, None))

    names = {
        library_name(preparation.build_index_identity("commit1", ep, opts.chunking, "thash"))
        for ep in (ep_a, ep_b)
    }
    assert len(names) == 2

    with embed_cache.EmbeddingCache(dir_a / "embeddings.sqlite3") as cache_a:
        built_a = build(ep_a, cache_a)
    with embed_cache.EmbeddingCache(dir_b / "embeddings.sqlite3") as cache_b:
        built_b = build(ep_b, cache_b)

    assert calls == [ep_a.base_url] * 2 + [ep_b.base_url] * 2
    assert (
        asyncio.run(built_a.index.dense_search(built_a.scope, [1.0, 0.0], 1))[0]["document_id"]
        == "doc-1"
    )
    assert (
        asyncio.run(built_b.index.dense_search(built_b.scope, [1.0, 0.0], 1))[0]["document_id"]
        == "doc-2"
    )

    # Simulate moving an old cache from <data_dir>/ into <data_dir>/providers/<fp[:16]>/
    ep_c = providers.ModelEndpoint("http://localhost:11436/v1", "ollama", "nomic-embed-text")
    dir_c = provider_dir(tmp_path, ep_c.base_url)
    dir_c.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dir_a / "embeddings.sqlite3", dir_c / "embeddings.sqlite3")

    calls.clear()
    with embed_cache.EmbeddingCache(dir_c / "embeddings.sqlite3") as cache_c:
        built_c = build(ep_c, cache_c)
    assert calls == []
    assert built_c.chunk_count == built_a.chunk_count
    assert (
        asyncio.run(built_c.index.dense_search(built_c.scope, [1.0, 0.0], 1))[0]["document_id"]
        == "doc-1"
    )
