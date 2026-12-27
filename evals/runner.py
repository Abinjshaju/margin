"""Orchestrate resumable real runs, keeping data and publication boundaries explicit."""

import asyncio
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from evals import results
from evals.budget import check_budget
from evals.dataset import iter_documents, load_questions
from evals.download import DEFAULT_DATA_DIR, file_hash
from evals.embed_cache import EmbeddingCache
from evals.execution import Execution, execute
from evals.indexing import build_index, token_counter
from evals.manifest import ids_hash, load_manifest
from evals.provenance import provenance, require_clean_checkout
from evals.records import Question
from evals.scoring import InvalidRun
from evals.setups import SETUPS
from margin.services.providers import ModelEndpoint, resolve_endpoint
from margin.services.search import RetrievalConfig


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


def _validate_options(
    setups: Sequence[str],
    split: str,
    variant: str,
    limit_documents: int | None,
    limit_questions: int | None,
    chunking: str = "chars-4000",
) -> None:
    RetrievalConfig(chunking=chunking)
    if not setups or len(set(setups)) != len(setups) or any(name not in SETUPS for name in setups):
        raise ValueError("Select unique known setups")
    if split not in {"tuning", "heldout"} or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", variant
    ):
        raise ValueError("Invalid split or variant name")
    if any(limit is not None and limit < 1 for limit in (limit_documents, limit_questions)):
        raise ValueError("Run limits must be positive")


@dataclass
class PreparedRun:
    questions: list[Question]
    endpoint: ModelEndpoint
    log: results.RunLog
    index_identity: dict[str, Any]
    stem: str
    partial: bool


def _prepare_run(
    setups: list[str],
    split: Literal["tuning", "heldout"],
    variant: str,
    max_cost: float,
    data_dir: Path,
    limit_documents: int | None,
    limit_questions: int | None,
    chunking: str = "chars-4000",
) -> PreparedRun:
    commit = require_clean_checkout()
    endpoint = resolve_endpoint("embedding")
    check_budget(endpoint, max_cost)
    description = load_manifest()
    text_hash = _validate_sample(data_dir)
    questions = load_questions(data_dir, split)[:limit_questions]
    if not any(question.expected_doc_ids for question in questions):
        raise ValueError("No scorable questions selected")
    partial = limit_documents is not None or limit_questions is not None
    settings = {
        "setup_names": setups,
        "chunking": chunking,
        "split": split,
        "variant": variant,
        "max_cost": max_cost,
        "limit_documents": limit_documents,
        "limit_questions": limit_questions,
        "partial": partial,
    }
    identity = provenance(
        commit, description.revision, description.sample_ids_sha256, endpoint, settings
    )
    identity["sample_text_hash"] = text_hash
    stem = f"{variant}-{split}" + ("-partial" if partial else "")
    log = results.RunLog(data_dir / "runs" / f"{stem}.jsonl", identity)
    index_identity: dict[str, Any] = {
        "commit": commit,
        "model": endpoint.model,
        "chunking": chunking,
        "sample": text_hash,
        "limit_documents": limit_documents,
    }
    return PreparedRun(questions, endpoint, log, index_identity, stem, partial)


async def _run(
    setups: list[str],
    split: Literal["tuning", "heldout"],
    variant: str,
    max_cost: float,
    data_dir: Path,
    limit_documents: int | None,
    limit_questions: int | None,
    chunking: str = "chars-4000",
) -> Path:
    prepared = _prepare_run(
        setups, split, variant, max_cost, data_dir, limit_documents, limit_questions, chunking
    )
    documents = islice(iter_documents(data_dir), limit_documents)
    with EmbeddingCache(data_dir / "embeddings.sqlite3") as cache:
        built = await build_index(
            data_dir,
            documents,
            prepared.endpoint,
            cache,
            max_cost,
            prepared.index_identity,
            _checked_counter(prepared.log),
            chunking,
        )
        summary = await execute(
            Execution(
                built,
                prepared.questions,
                setups,
                prepared.endpoint,
                max_cost,
                cache,
                prepared.log,
                prepared.partial,
                chunking,
            )
        )
    target = data_dir / "runs" if prepared.partial else results.RESULTS_DIR
    return results.write_summary(target / f"{prepared.stem}.json", summary)


def _checked_counter(log: results.RunLog) -> Callable[[str], int]:
    try:
        return token_counter()
    except Exception as error:
        # Initialization may fail in download, archive parsing or tokenizer loading.
        log.invalidate("FlashRank tokenizer initialization failed")
        raise InvalidRun("Tokenizer initialization failed; evaluation is invalid") from error


def run(
    setups: Sequence[str],
    split: Literal["tuning", "heldout"],
    variant: str,
    max_cost: float = 0.0,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    limit_documents: int | None = None,
    limit_questions: int | None = None,
    chunking: str = "chars-4000",
) -> Path:
    _validate_options(setups, split, variant, limit_documents, limit_questions, chunking)
    return asyncio.run(
        _run(
            list(setups),
            split,
            variant,
            max_cost,
            data_dir,
            limit_documents,
            limit_questions,
            chunking,
        )
    )
