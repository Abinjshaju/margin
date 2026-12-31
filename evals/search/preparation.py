"""Shared preparation helpers for search and answer evaluation runs."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.dataset.download import file_hash
from evals.dataset.loading import iter_documents
from evals.dataset.manifest import ids_hash, load_manifest
from evals.errors import InvalidRun
from evals.provenance import provider_fingerprint
from evals.search.indexing import token_counter
from margin.services.providers import ModelEndpoint


def validate_sample(data_dir: Path) -> str:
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


def checked_counter() -> Callable[[str], int]:
    try:
        return token_counter()
    except Exception as error:
        # Initialization may fail in download, archive parsing or tokenizer loading.
        raise InvalidRun("Tokenizer initialization failed; evaluation is invalid") from error


def build_index_identity(
    commit: str,
    endpoint: ModelEndpoint,
    chunking: str,
    sample_hash: str,
    limit_documents: int | None = None,
) -> dict[str, Any]:
    return {
        "commit": commit,
        "model": endpoint.model,
        "provider": provider_fingerprint(endpoint.base_url),
        "chunking": chunking,
        "sample": sample_hash,
        "limit_documents": limit_documents,
    }
