"""Portable run identity without machine names, credentials or filesystem paths."""

import hashlib
import logging
import os
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from evals.setups import configured_setups
from margin.services.providers import ModelEndpoint
from margin.services.ranker import RERANKER_MODEL
from margin.services.search import RetrievalConfig

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def current_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def require_clean_checkout() -> str:
    result = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT, check=False)
    if result.returncode:
        raise ValueError("Real evaluations require no uncommitted changes to tracked files")
    return current_commit()


def _machine_probe() -> dict[str, object]:
    if platform.system() == "Darwin":
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.PIPE
        ).strip()
        memory = int(
            subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.PIPE
            )
        )
    else:
        chip = platform.processor() or platform.machine()
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {"chip": chip, "memory_bytes": memory}


def machine_info() -> dict[str, object]:
    try:
        return _machine_probe()
    except (OSError, subprocess.CalledProcessError, ValueError):
        logger.warning("Hardware probe unavailable; provenance records null chip and memory")
        return {"chip": None, "memory_bytes": None, "architecture": platform.machine()}


def provider_fingerprint(base_url: str | None) -> str:
    """Return the stable SHA-256 fingerprint for an endpoint base URL."""
    return hashlib.sha256((base_url or "openai").encode()).hexdigest()


def provider_dir(data_dir: Path, base_url: str | None) -> Path:
    """Isolate cached embeddings and Chroma indexes per provider endpoint."""
    return data_dir / "providers" / provider_fingerprint(base_url)[:16]


def provenance(
    commit: str, revision: str, sample_hash: str, endpoint: ModelEndpoint, settings: dict[str, Any]
) -> dict[str, Any]:
    setups = configured_setups(
        RetrievalConfig(
            chunking=settings.get("chunking", "chars-4000"),
            tokenizer=settings.get("tokenizer", "whitespace"),
        )
    )
    machine = machine_info()
    if not settings.get("smoke") and (machine["chip"] is None or machine["memory_bytes"] is None):
        raise ValueError("Real evaluations require available machine chip and memory information")
    return {
        "commit": commit,
        "dataset_revision": revision,
        "sample_hash": sample_hash,
        "models": {"embedding": endpoint.model, "reranker": RERANKER_MODEL},
        "provider_fingerprint": provider_fingerprint(endpoint.base_url),
        "settings": {
            **settings,
            "setups": {name: asdict(setups[name]) for name in settings["setup_names"]},
        },
        "machine": machine,
        "libraries": {
            name: version(name)
            for name in (
                "chromadb",
                "flashrank",
                "openai",
                "rank-bm25",
                "pypdfium2",
                "pyarrow",
                "tokenizers",
            )
        },
        "python": platform.python_version(),
    }
