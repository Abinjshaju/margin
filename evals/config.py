"""Shared reproducibility defaults for dataset preparation and measurements."""

from pathlib import Path

DEFAULT_SEED = 20261227
REVISION = "69916e31c68aa5963c00248fd7f0bc12d04fd235"
DEFAULT_DATA_DIR = Path("data/evals/enterprise-rag-bench") / REVISION
