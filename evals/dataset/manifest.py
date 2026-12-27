"""Deterministic, reviewable preparation artifacts and overwrite protection."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Manifest:
    dataset: str
    revision: str
    file_hashes: dict[str, str]
    seed: int
    sample_size: int
    source_counts: dict[str, int]
    sample_ids_sha256: str
    splits: dict[str, list[str]]
    repeated_ids: list[str]


def _ids_bytes(ids: list[str]) -> bytes:
    return ("\n".join(sorted(ids)) + "\n").encode("utf-8")


def artifact_bytes(description: Manifest, ids: list[str]) -> dict[str, bytes]:
    return {
        "sample_ids.txt": _ids_bytes(ids),
        "manifest.json": (
            json.dumps(asdict(description), indent=2, sort_keys=True) + "\n"
        ).encode(),
    }


def ids_hash(ids: list[str]) -> str:
    return hashlib.sha256(_ids_bytes(ids)).hexdigest()


def check_artifacts(outputs: dict[str, bytes], update: bool) -> None:
    for name, contents in outputs.items():
        path = ARTIFACT_DIR / name
        if path.exists() and path.read_bytes() != contents and not update:
            raise ValueError(
                f"{name} differs from the recorded artifact; use --update to replace it"
            )


def write_artifacts(outputs: dict[str, bytes]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for name, contents in outputs.items():
        (ARTIFACT_DIR / name).write_bytes(contents)


def load_manifest() -> Manifest:
    path = ARTIFACT_DIR / "manifest.json"
    if not path.exists():
        raise ValueError("No manifest recorded; run python -m evals prepare first")
    return Manifest(**json.loads(path.read_text()))
