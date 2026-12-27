"""Tiny invented data through real chunking, Chroma/BM25, fusion and scoring."""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers

from evals.identity import fingerprint
from evals.options import RunOptions
from evals.provenance import current_commit, provenance
from evals.records import Document, Question
from evals.results import RunLog
from evals.search.embed_cache import EmbeddingCache
from evals.search.execution import Execution, execute
from evals.search.indexing import IndexBuild, build_index
from margin.services.providers import ModelEndpoint
from margin.services.search.config import TokenizerMode

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "smoke.json"


class FakeRanker:
    def rerank(self, request: Any) -> list[dict[str, Any]]:
        terms = set(request.query.lower().split())
        rows = [
            {**row, "score": float(len(terms & set(row["text"].lower().split())))}
            for row in request.passages
        ]
        return sorted(rows, key=lambda row: row["score"], reverse=True)


async def _smoke(data_dir: Path, fixture: dict[str, Any], options: RunOptions) -> dict[str, Any]:
    documents = [
        Document(row["id"], "invented", row["title"], row["text"]) for row in fixture["documents"]
    ]
    questions = [
        Question(row["id"], "invented", row["text"], tuple(row["expected"]), "", ())
        for row in fixture["questions"]
    ]
    vectors = {row["text"]: row["vector"] for row in fixture["documents"] + fixture["questions"]}

    async def fake_embed(texts: list[str], kind: str, endpoint: object = None) -> list[list[float]]:
        del kind, endpoint
        return [vectors[text] for text in texts]

    endpoint = ModelEndpoint("http://localhost", "ollama", "fixed-vectors")
    identity = provenance(
        current_commit(),
        "invented-v1",
        fingerprint(fixture),
        endpoint,
        {**options.settings(), "smoke": True},
    )
    identity["models"]["reranker"] = "fake-overlap"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    with (
        patch("margin.services.tokens.load_tokenizer", lambda: tokenizer),
        patch("evals.search.embed_cache.embed_texts", fake_embed),
        patch("margin.services.search.pipeline.embed_texts", fake_embed),
        patch("margin.services.search.reranking.get_flashrank_ranker", return_value=FakeRanker()),
        EmbeddingCache(data_dir / "vectors.sqlite3") as cache,
    ):
        built = await build_index(documents, IndexBuild(options, endpoint, cache, identity, None))
        log = RunLog(data_dir / "raw.jsonl", identity)
        return await execute(Execution(built, questions, options, endpoint, cache, log))


def run_smoke(
    *, chunking: str = "chars-4000", tokenizer: TokenizerMode = "whitespace"
) -> dict[str, Any]:
    fixture = json.loads(FIXTURE.read_text())
    with tempfile.TemporaryDirectory(prefix="margin-smoke-", dir=Path.cwd()) as directory:
        options = RunOptions(data_dir=Path(directory), chunking=chunking, tokenizer=tokenizer)
        summary = asyncio.run(_smoke(Path(directory), fixture, options))
    for setup in summary["setups"].values():
        if setup["means"]["recall@5"] != 1.0 or setup["means"]["mrr@10"] != 1.0:
            raise AssertionError(
                "Smoke scores differ from the fixture's expected perfect first hit"
            )
    return summary
