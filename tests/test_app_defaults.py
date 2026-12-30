from __future__ import annotations

import asyncio
from io import BytesIO

import chromadb
from fastapi import UploadFile

from evals.chroma import app as chroma_app
from evals.chroma import ingestion
from margin.services import retrieval, tokens
from margin.services.chunking import chunk_text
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


def test_app_default_matches_baseline_config() -> None:
    app_default = RetrievalConfig.app_default()
    baseline = RetrievalConfig.baseline()

    assert (app_default.chunking, app_default.tokenizer) == (baseline.chunking, baseline.tokenizer)
    assert (app_default.chunking, app_default.tokenizer) == ("chars-4000", "whitespace")
    assert (app_default.expand, app_default.steps) == (True, True)
    assert (baseline.expand, baseline.steps) == (False, False)
    assert (
        app_default.keyword,
        app_default.dense,
        app_default.rerank,
        app_default.candidate_k,
    ) == (True, True, True, 25)


def test_process_document_and_retrieve_match_baseline_behavior(tmp_path, monkeypatch) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="app_defaults_test")

    # Page 1 has >384 tokens but <4000 chars: 1 chunk under chars-4000 (vs 2+ under tokens-384).
    long_page = " ".join("word" for _ in range(500))
    # Page 2 has "Revenue:" which matches "Revenue:" but not "Revenue?" under whitespace.
    revenue_page = "Quarterly Revenue: $42M."
    # Page 3 ensures N=3 so BM25 IDF for a 1-doc term is positive.
    filler_page = "Appendix notes and methodology."

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        if kind == "query":
            return [[1.0, 0.0]]
        # Give page 1 the highest dense score so page 2 wins only when BM25 matches.
        return [[1.0, 0.0] if "word" in t else [0.1, 1.0] for t in texts]

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(chroma_app, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls.baseline()),
    )
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "read_pdf",
        lambda _contents, _limits: [
            {"text": long_page, "page": 1},
            {"text": revenue_page, "page": 2},
            {"text": filler_page, "page": 3},
        ],
    )

    upload = asyncio.run(ingestion.process_document(_make_upload("quarterly.pdf")))
    baseline_chunks = [
        c["text"]
        for c in (
            chunk_text(long_page, 1, chunking=RetrievalConfig.baseline().chunking)
            + chunk_text(revenue_page, 2, chunking=RetrievalConfig.baseline().chunking)
            + chunk_text(filler_page, 3, chunking=RetrievalConfig.baseline().chunking)
        )
    ]
    stored = collection.get(where={"document_id": upload.document_id}, include=["documents"])
    assert upload.chunks == len(baseline_chunks) == 3
    assert sorted(stored["documents"] or []) == sorted(baseline_chunks)

    # Under whitespace tokenization, "Revenue?" does not match "Revenue:", so dense wins (page 1).
    punctuation_result = asyncio.run(
        retrieval.retrieve(
            "Revenue?",
            *chroma_app.scope_and_index_for_document(upload.document_id, "whitespace"),
            k=1,
            use_reranker=False,
        )
    )
    assert len(punctuation_result.items) == 1
    assert punctuation_result.items[0]["page"] == 1

    # Exact whitespace token "Revenue:" matches page 2 via BM25 and wins at k=1.
    exact_result = asyncio.run(
        retrieval.retrieve(
            "Revenue:",
            *chroma_app.scope_and_index_for_document(upload.document_id, "whitespace"),
            k=1,
            use_reranker=False,
        )
    )
    assert len(exact_result.items) == 1
    assert exact_result.items[0]["page"] == 2
    assert "Revenue: $42M." in exact_result.items[0]["text"]


def test_mixed_collection_serves_short_passage_and_baseline_documents(
    tmp_path, monkeypatch, tokenizer
) -> None:
    del tokenizer
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="mixed_collection_test")

    short_passage_text = " ".join(["Aurora legacy telemetry report"] * 120)
    short_passage_chunks = [
        c["text"] for c in chunk_text(short_passage_text, 1, chunking="tokens-384")
    ]
    assert len(short_passage_chunks) >= 2
    collection.add(
        ids=[f"short-doc_p1_c{i}" for i in range(len(short_passage_chunks))],
        documents=short_passage_chunks,
        embeddings=_fake_embeddings(short_passage_chunks, kind="document"),
        metadatas=[
            {
                "document": "short-passage.pdf",
                "document_id": "short-doc",
                "page": 1,
                "chunk_id": i,
            }
            for i in range(len(short_passage_chunks))
        ],
    )

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        return _fake_embeddings(texts, kind=kind)

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(chroma_app, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(
        retrieval.RetrievalConfig,
        "app_default",
        classmethod(lambda cls: cls.baseline()),
    )
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr("margin.services.search.pipeline.embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "read_pdf",
        lambda _contents, _limits: [
            {"text": "Zephyr modern telemetry report with 980 active nodes.", "page": 2}
        ],
    )

    new_upload = asyncio.run(ingestion.process_document(_make_upload("modern.pdf")))

    short_result = asyncio.run(
        retrieval.retrieve(
            "Aurora telemetry?",
            *chroma_app.scope_and_index_for_document("short-doc", "whitespace"),
            k=3,
            use_reranker=False,
        )
    )
    new_result = asyncio.run(
        retrieval.retrieve(
            "Zephyr telemetry?",
            *chroma_app.scope_and_index_for_document(new_upload.document_id, "whitespace"),
            k=3,
            use_reranker=False,
        )
    )

    assert short_result.items
    assert all(item["document_id"] == "short-doc" for item in short_result.items)
    assert "Aurora" in short_result.items[0]["text"]

    assert len(new_result.items) == 1
    assert new_result.items[0]["document_id"] == new_upload.document_id
    assert "Zephyr" in new_result.items[0]["text"]


def test_process_document_succeeds_when_tokenizer_unavailable(tmp_path, monkeypatch) -> None:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(name="fallback_upload_test")

    text = " ".join(f"tok{i}" for i in range(600))

    async def fake_embed(texts: list[str], *, kind: str = "document") -> list[list[float]]:
        return _fake_embeddings(texts, kind=kind)

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: collection)
    monkeypatch.setattr(ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr(
        ingestion,
        "read_pdf",
        lambda _contents, _limits: [{"text": text, "page": 1}],
    )
    monkeypatch.setattr(
        tokens,
        "load_tokenizer",
        lambda: (_ for _ in ()).throw(RuntimeError("tokenizer unavailable")),
    )

    upload = asyncio.run(ingestion.process_document(_make_upload("fallback.pdf")))

    stored = collection.get(where={"document_id": upload.document_id}, include=["documents"])
    docs = stored["documents"] or []
    expected_chunks = chunk_text(text, 1, chunking="chars-4000")
    assert upload.chunks == len(docs) == len(expected_chunks)
