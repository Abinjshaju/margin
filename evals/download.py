"""Pinned dataset identities and verified local/HTTPS file acquisition."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
REVISION = "69916e31c68aa5963c00248fd7f0bc12d04fd235"
DEFAULT_DATA_DIR = Path("data/evals/enterprise-rag-bench") / REVISION
READ_BYTES = 1024 * 1024


@dataclass(frozen=True)
class FileSpec:
    name: str
    remote_path: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{self.remote_path}"


FILES = (
    FileSpec(
        "questions.parquet",
        "data/questions/test.parquet",
        408737,
        "e25066f4eff3843dd0f3df0d1348113471e072e75007ffe390a0aa83f2a80af2",
    ),
    FileSpec(
        "documents.parquet",
        "data/documents/test.parquet",
        1409893131,
        "6b0747bf160af9427b12101537d53056ac592ada9831c1a98ae01fa50a8d2a9f",
    ),
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, spec: FileSpec) -> None:
    if path.stat().st_size != spec.size:
        raise ValueError(f"Size verification failed for {spec.name}")
    if file_hash(path) != spec.sha256:
        raise ValueError(f"Checksum verification failed for {spec.name}")


def download_file(path: Path, spec: FileSpec) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(spec.url, timeout=60) as response, partial.open("wb") as stream:
            total = 0
            while block := response.read(READ_BYTES):
                total += len(block)
                if total > spec.size:
                    raise ValueError(f"Size verification failed for {spec.name}")
                stream.write(block)
        verify_file(partial, spec)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def ensure_files(data_dir: Path, specs: Sequence[FileSpec]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    # Reject corrupt local data before attempting any missing-file downloads.
    for spec in specs:
        path = data_dir / spec.name
        if path.exists():
            verify_file(path, spec)
    for spec in specs:
        path = data_dir / spec.name
        if not path.exists():
            download_file(path, spec)
