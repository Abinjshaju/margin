"""Orchestrate resumable real runs, keeping data and publication boundaries explicit."""

import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from evals import results
from evals.budget import check_budget
from evals.dataset import iter_documents, load_questions
from evals.download import file_hash
from evals.embed_cache import EmbeddingCache
from evals.execution import Execution, execute
from evals.indexing import IndexBuild, build_index, token_counter
from evals.manifest import ids_hash, load_manifest
from evals.options import RunOptions
from evals.provenance import provenance, require_clean_checkout
from evals.records import Question
from evals.scoring import InvalidRun
from margin.services.providers import ModelEndpoint, resolve_endpoint


def _validate_sample(data_dir: Path) -> str:
    description = load_manifest()
    ids, counts = [], Counter[str]()
    for document in iter_documents(data_dir):
        ids.append(document.id)
        counts[document.source] += 1
    if len(set(ids)) != description.sample_size or len(ids) != description.sample_size:
        raise ValueError("Sample document count or uniqueness differs from the manifest")
    if ids_hash(ids) != description.sample_ids_sha256 or dict(counts) != description.source_counts:
        raise ValueError("Sample IDs or source counts differ from the manifest")
    return file_hash(data_dir / "sample.jsonl")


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
    text_hash = _validate_sample(options.data_dir)
    questions = load_questions(options.data_dir, options.split)[: options.limit_questions]
    if not any(question.expected_doc_ids for question in questions):
        raise ValueError("No scorable questions selected")
    identity = provenance(
        commit, description.revision, description.sample_ids_sha256, endpoint, options.settings()
    )
    identity["sample_text_hash"] = text_hash
    stem = f"{options.variant}-{options.split}" + ("-partial" if options.partial else "")
    log = results.RunLog(options.data_dir / "runs" / f"{stem}.jsonl", identity)
    index_identity: dict[str, Any] = {
        "commit": commit,
        "model": endpoint.model,
        "chunking": options.chunking,
        "sample": text_hash,
        "limit_documents": options.limit_documents,
    }
    return PreparedRun(questions, endpoint, log, index_identity, stem)


async def _run(options: RunOptions) -> Path:
    prepared = _prepare_run(options)
    documents = islice(iter_documents(options.data_dir), options.limit_documents)
    with EmbeddingCache(options.data_dir / "embeddings.sqlite3") as cache:
        build = IndexBuild(
            options,
            prepared.endpoint,
            cache,
            prepared.index_identity,
            _checked_counter(prepared.log),
        )
        built = await build_index(documents, build)
        summary = await execute(
            Execution(built, prepared.questions, options, prepared.endpoint, cache, prepared.log)
        )
    target = options.data_dir / "runs" if options.partial else results.RESULTS_DIR
    return results.write_summary(target / f"{prepared.stem}.json", summary)


def _checked_counter(log: results.RunLog) -> Callable[[str], int]:
    try:
        return token_counter()
    except Exception as error:
        # Initialization may fail in download, archive parsing or tokenizer loading.
        log.invalidate("FlashRank tokenizer initialization failed")
        raise InvalidRun("Tokenizer initialization failed; evaluation is invalid") from error


def run(options: RunOptions) -> Path:
    return asyncio.run(_run(options))
