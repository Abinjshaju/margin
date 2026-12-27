from __future__ import annotations

import asyncio
from io import BytesIO
from math import ceil

import chromadb
from fastapi import UploadFile

from margin.services import ingestion, retrieval, tokens
from margin.services.search.config import RetrievalConfig


def _make_upload(filename: str = "sample.pdf") -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(b"%PDF-1.4\n%fake\n"))


def _fake_embeddings(texts: list[str], *, kind: str) -> list[list[float]]:
    del kind
    vectors: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        vectors.append(
            [
                1.0 if "legacy" in lowered or "aurora" in lowered else 0.0,
                1.0 if "modern" in lowered or "zephyr" in lowered else 0.0,
                float(len(text) % 17 + 1),
            ]
        )
    return vectors


def test_app_default_and_baseline_configs_are_distinct() -> None:
    app_default = RetrievalConfig.app_default()
    baseline = RetrievalConfig.baseline()

    assert (app_default.chunking, app_default.tokenizer) == ("tokens-384", "normalized")
    assert (baseline.chunking, baseline.tokenizer) == ("chars-4000", "whitespace")
    assert (
        app_default.keyword,
        app_default.dense,
        app_default.rerank,
        app_default.candidate_k,
    ) == (True, True, True, 25)


def test_process_document_and_retrieve_use_shared_app_defaults(
    tmp_path, monkeypatch, tokenizer
) -> None:
    del tokenizer
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="app_defaults_test")

    # Page 1 has >384 tokens under tokens-384 (<4000 chars, so 1 chunk under chars-4000).
    long_page = " ".join("word" for _ in range(500))
    # Page 2 has "Revenue:" which matches query "Revenue?" only under normalized tokenization.
    revenue_page = "Quarterly Revenue: $42M."

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        if kind == "query":
            return [[1.0, 0.0]]
        # Give page 1 a higher dense score than page 2 so k=1 requires normalized BM25 to win.
        return [[1.0, 0.0] if "Revenue:" not in t else [0.1, 1.0] for t in texts]

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "extract_pages",
        lambda _contents: [
            {"text": long_page, "page": 1},
            {"text": revenue_page, "page": 2},
        ],
    )

    upload = asyncio.run(ingestion.process_document(_make_upload("quarterly.pdf")))
    # 500 tokens on page 1 splits into 2+ chunks under tokens-384, plus 1 chunk on page 2.
    assert upload.chunks >= 3

    result = asyncio.run(
        retrieval.retrieve(
            "Revenue?",
            k=1,
            document_id=upload.document_id,
            use_reranker=False,
        )
    )
    assert len(result.items) == 1
    assert result.items[0]["page"] == 2
    assert "Revenue: $42M." in result.items[0]["text"]


def test_mixed_collection_serves_legacy_and_new_documents(tmp_path, monkeypatch, tokenizer) -> None:
    del tokenizer
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="mixed_collection_test")

    legacy_text = "Aurora legacy telemetry report with 1200 active sensors."
    collection.add(
        ids=["legacy-doc_p1_c0"],
        documents=[legacy_text],
        embeddings=_fake_embeddings([legacy_text], kind="document"),
        metadatas=[
            {
                "document": "legacy.pdf",
                "document_id": "legacy-doc",
                "page": 1,
                "chunk_id": 0,
            }
        ],
    )

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        return _fake_embeddings(texts, kind=kind)

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(retrieval, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "extract_pages",
        lambda _contents: [
            {"text": "Zephyr modern telemetry report with 980 active nodes.", "page": 2}
        ],
    )

    new_upload = asyncio.run(ingestion.process_document(_make_upload("modern.pdf")))

    legacy_result = asyncio.run(
        retrieval.retrieve(
            "Aurora telemetry?",
            k=3,
            document_id="legacy-doc",
            use_reranker=False,
        )
    )
    new_result = asyncio.run(
        retrieval.retrieve(
            "Zephyr telemetry?",
            k=3,
            document_id=new_upload.document_id,
            use_reranker=False,
        )
    )

    assert len(legacy_result.items) == 1
    assert legacy_result.items[0]["document_id"] == "legacy-doc"
    assert "Aurora" in legacy_result.items[0]["text"]

    assert len(new_result.items) == 1
    assert new_result.items[0]["document_id"] == new_upload.document_id
    assert "Zephyr" in new_result.items[0]["text"]


def test_process_document_succeeds_with_capped_fallback_when_tokenizer_unavailable(
    tmp_path, monkeypatch
) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="fallback_upload_test")

    text = " ".join(f"tok{i}" for i in range(600))

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        return _fake_embeddings(texts, kind=kind)

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "extract_pages",
        lambda _contents: [{"text": text, "page": 1}],
    )
    monkeypatch.setattr(
        tokens,
        "load_tokenizer",
        lambda: (_ for _ in ()).throw(RuntimeError("tokenizer unavailable")),
    )

    upload = asyncio.run(ingestion.process_document(_make_upload("fallback.pdf")))

    stored = collection.get(where={"document_id": upload.document_id}, include=["documents"])
    docs = stored["documents"] or []
    assert upload.chunks == len(docs)
    assert upload.chunks > 1
    # Fallback treats each 2 characters as 1 token: ceil(len(doc) / 2) <= 384.
    assert all(ceil(len(doc) / 2) <= 384 for doc in docs)
