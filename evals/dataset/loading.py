"""Prepare a verified, reproducible sample and expose evaluation data loaders."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from evals.config import DEFAULT_SEED, REVISION
from evals.dataset import manifest
from evals.dataset.download import DATASET, FILES, ensure_files, verify_file
from evals.dataset.manifest import Manifest
from evals.dataset.parquet import read_questions, read_sources, select_documents
from evals.dataset.sampling import plan_sample, split_questions
from evals.records import Document, Question

__all__ = ["Document", "Question", "iter_documents", "load_questions", "prepare"]


def prepare(
    data_dir: Path, sample_size: int = 20_000, seed: int = DEFAULT_SEED, *, update: bool = False
) -> Manifest:
    ensure_files(data_dir, FILES)
    questions = read_questions(data_dir / "questions.parquet")
    expected = {doc for question in questions for doc in question.expected_doc_ids}
    inventory = read_sources(data_dir / "documents.parquet", expected)
    plan = plan_sample(inventory.sources, expected, sample_size, seed)
    documents = select_documents(data_dir / "documents.parquet", plan)
    ids = [document.id for document in documents]
    description = Manifest(
        dataset=DATASET,
        revision=REVISION,
        file_hashes={spec.name: spec.sha256 for spec in FILES},
        seed=seed,
        sample_size=sample_size,
        source_counts=dict(sorted(Counter(document.source for document in documents).items())),
        sample_ids_sha256=manifest.ids_hash(ids),
        splits=split_questions(questions, seed),
        repeated_ids=list(inventory.repeated_ids),
    )
    outputs = manifest.artifact_bytes(description, ids)
    manifest.check_artifacts(outputs, update)
    _write_sample(data_dir / "sample.jsonl", documents)
    manifest.write_artifacts(outputs)
    return description


def _write_sample(path: Path, documents: list[Document]) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as stream:
            for document in documents:
                stream.write(
                    json.dumps(asdict(document), sort_keys=True, ensure_ascii=False) + "\n"
                )
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_questions(data_dir: Path, split: Literal["tuning", "heldout"]) -> list[Question]:
    if split not in {"tuning", "heldout"}:
        raise ValueError("split must be tuning or heldout")
    description = manifest.load_manifest()
    question_spec = next(spec for spec in FILES if spec.name == "questions.parquet")
    verify_file(data_dir / question_spec.name, question_spec)
    questions = {
        question.id: question for question in read_questions(data_dir / question_spec.name)
    }
    ids = description.splits[split]
    if not set(ids) <= questions.keys():
        raise ValueError("Manifest split contains missing questions")
    return [questions[doc] for doc in ids]


def iter_documents(data_dir: Path) -> Iterator[Document]:
    with (data_dir / "sample.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield Document(**json.loads(line))
