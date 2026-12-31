"""Orchestrate resumable real runs, keeping data and publication boundaries explicit."""

import asyncio
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from evals import results
from evals.budget import check_budget
from evals.dataset.loading import iter_documents, load_questions
from evals.dataset.manifest import load_manifest
from evals.errors import InvalidRun
from evals.options import RunOptions
from evals.provenance import provenance, provider_dir, require_clean_checkout
from evals.records import Question
from evals.search.embed_cache import EmbeddingCache
from evals.search.execution import Execution, execute
from evals.search.indexing import build_index
from evals.search.library import open_library
from evals.search.preparation import build_index_identity, checked_counter, validate_sample
from margin.services.providers import ModelEndpoint, resolve_endpoint


@dataclass
class PreparedRun:
    questions: list[Question]
    endpoint: ModelEndpoint
    log: results.RunLog
    index_identity: dict[str, Any]
    stem: str


def _prepare_run(options: RunOptions) -> PreparedRun:
    commit = require_clean_checkout()
    endpoint = resolve_endpoint("embedding")
    check_budget(endpoint, options.max_cost)
    description = load_manifest()
    text_hash = validate_sample(options.data_dir)
    questions = load_questions(options.data_dir, options.split)[: options.limit_questions]
    if not any(question.expected_doc_ids for question in questions):
        raise ValueError("No scorable questions selected")
    identity = provenance(
        commit, description.revision, description.sample_ids_sha256, endpoint, options.settings()
    )
    identity["sample_text_hash"] = text_hash
    stem = f"{options.variant}-{options.split}" + ("-partial" if options.partial else "")
    log = results.RunLog(options.data_dir / "runs" / f"{stem}.jsonl", identity)
    idx_identity = build_index_identity(
        commit, endpoint, options.chunking, text_hash, options.limit_documents
    )
    return PreparedRun(questions, endpoint, log, idx_identity, stem)


async def _run(options: RunOptions) -> Path:
    prepared = _prepare_run(options)
    documents = islice(iter_documents(options.data_dir), options.limit_documents)
    cache_path = provider_dir(options.data_dir, prepared.endpoint.base_url) / "embeddings.sqlite3"
    with EmbeddingCache(cache_path) as cache:
        try:
            counter = checked_counter()
        except InvalidRun as error:
            prepared.log.invalidate(str(error))
            raise
        endpoint = prepared.endpoint
        embed = cache.document_embedder(endpoint, options.max_cost)
        async with open_library(prepared.index_identity, options.data_dir, embed) as store:
            built = await build_index(documents, options, endpoint.model, store, counter)
            summary = await execute(
                Execution(built, prepared.questions, options, endpoint, cache, prepared.log)
            )
    target = options.data_dir / "runs" if options.partial else results.RESULTS_DIR
    return results.write_summary(target / f"{prepared.stem}.json", summary)


def run(options: RunOptions) -> Path:
    return asyncio.run(_run(options))
