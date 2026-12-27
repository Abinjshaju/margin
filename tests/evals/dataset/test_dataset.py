import hashlib
import json
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evals import download
from evals.dataset import loading as dataset
from evals.dataset import manifest
from evals.dataset.loading import Document, Question, iter_documents, load_questions, prepare
from evals.download import FileSpec

TYPE_COUNTS = {
    "basic": 175,
    "semantic": 125,
    "intra_document_reasoning": 40,
    "project_related": 40,
    "constrained": 30,
    "conflicting_info": 20,
    "completeness": 20,
    "miscellaneous": 20,
    "high_level": 10,
    "info_not_found": 20,
}


@pytest.fixture
def local_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(manifest, "ARTIFACT_DIR", artifacts)
    network = Mock(side_effect=AssertionError("Tests must never use the network"))
    monkeypatch.setattr(download, "urlopen", network)

    def write(documents=None, questions=None, directory=None):
        directory = directory or tmp_path / "data"
        directory.mkdir(parents=True, exist_ok=True)
        if documents is None:
            documents = [
                {
                    "doc_id": f"{source}-{index:03}",
                    "source_type": source,
                    "title": f"Title {index}",
                    "content": f"Content {source} {index}",
                }
                for source, count in (("chat", 60), ("wiki", 40))
                for index in range(count)
            ]
        if questions is None:
            questions = [
                {
                    "question_id": f"{kind}-{index:03}",
                    "question_type": kind,
                    "source_types": ["chat", "wiki"],
                    "question": f"Question {kind} {index}",
                    "expected_doc_ids": []
                    if kind in {"high_level", "info_not_found"}
                    else ["chat-000", "wiki-000"],
                    "gold_answer": "Reference answer",
                    "answer_facts": ["Reference fact"],
                }
                for kind, count in TYPE_COUNTS.items()
                for index in range(count)
            ]
        files = []
        for name, rows in (("questions", questions), ("documents", documents)):
            path = directory / f"{name}.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            files.append(
                FileSpec(
                    path.name,
                    f"data/{name}/test.parquet",
                    path.stat().st_size,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        monkeypatch.setattr(dataset, "FILES", tuple(files))
        return directory, artifacts

    return write


def test_prepare_keeps_expected_documents_and_source_shares(local_data) -> None:
    directory, _ = local_data()
    result = prepare(directory, sample_size=20)
    documents = list(iter_documents(directory))
    assert len(documents) == 20
    assert {"chat-000", "wiki-000"} <= {document.id for document in documents}
    assert Counter(document.source for document in documents) == {"chat": 12, "wiki": 8}
    assert result.source_counts == {"chat": 12, "wiki": 8}
    assert documents[0].text == f"{documents[0].title}\n\nContent {documents[0].source} 0"


def test_prepare_splits_500_questions_200_300_by_type_without_overlap(local_data) -> None:
    directory, _ = local_data()
    prepare(directory, sample_size=20)
    tuning = load_questions(directory, "tuning")
    heldout = load_questions(directory, "heldout")
    assert len(tuning) == 200 and len(heldout) == 300
    assert not {question.id for question in tuning} & {question.id for question in heldout}
    assert Counter(question.type for question in tuning) == {
        kind: count * 2 // 5 for kind, count in TYPE_COUNTS.items()
    }
    assert Counter(question.type for question in heldout) == {
        kind: count * 3 // 5 for kind, count in TYPE_COUNTS.items()
    }
    assert sum(bool(question.expected_doc_ids) for question in tuning + heldout) == 470
    with pytest.raises(FrozenInstanceError):
        tuning[0].text = "changed"
    with pytest.raises(FrozenInstanceError):
        next(iter_documents(directory)).text = "changed"
    assert isinstance(tuning[0], Question) and isinstance(next(iter_documents(directory)), Document)


def test_rerun_produces_identical_bytes_and_sorted_ids(local_data) -> None:
    directory, artifacts = local_data()
    prepare(directory, sample_size=20)
    paths = [directory / "sample.jsonl", artifacts / "sample_ids.txt", artifacts / "manifest.json"]
    before = [path.read_bytes() for path in paths]
    prepare(directory, sample_size=20)
    assert [path.read_bytes() for path in paths] == before
    ids = (artifacts / "sample_ids.txt").read_text().splitlines()
    assert ids == sorted(ids)
    description = json.loads((artifacts / "manifest.json").read_text())
    assert description["sample_ids_sha256"] == hashlib.sha256(before[1]).hexdigest()
    assert description["revision"] == "69916e31c68aa5963c00248fd7f0bc12d04fd235"
    assert str(directory) not in (artifacts / "manifest.json").read_text()


def test_parquet_row_order_does_not_change_sampling_or_splits(local_data) -> None:
    directory, artifacts = local_data()
    prepare(directory, sample_size=20)
    ids = (artifacts / "sample_ids.txt").read_bytes()
    sample = (directory / "sample.jsonl").read_bytes()
    splits = json.loads((artifacts / "manifest.json").read_text())["splits"]
    documents = pq.read_table(directory / "documents.parquet").to_pylist()
    questions = pq.read_table(directory / "questions.parquet").to_pylist()
    other, _ = local_data(
        list(reversed(documents)), list(reversed(questions)), directory / "reverse"
    )
    prepare(other, sample_size=20, update=True)
    assert (artifacts / "sample_ids.txt").read_bytes() == ids
    assert (other / "sample.jsonl").read_bytes() == sample
    assert json.loads((artifacts / "manifest.json").read_text())["splits"] == splits


def test_expected_documents_above_quota_reduce_other_sources_proportionally(local_data) -> None:
    rows = [
        {"doc_id": f"{source}-{index}", "source_type": source, "title": "Title", "content": "Text"}
        for source, count in (("a", 20), ("b", 40), ("c", 40))
        for index in range(count)
    ]
    questions = [
        {
            "question_id": f"q{index}",
            "question_type": "basic",
            "source_types": ["a"],
            "question": "Question",
            "expected_doc_ids": [f"a-{i}" for i in range(6)],
            "gold_answer": "Answer",
            "answer_facts": ["Fact"],
        }
        for index in range(5)
    ]
    directory, _ = local_data(rows, questions)
    result = prepare(directory, sample_size=10)
    assert result.source_counts == {"a": 6, "b": 2, "c": 2}
    assert {f"a-{i}" for i in range(6)} <= {document.id for document in iter_documents(directory)}


def test_empty_filler_is_skipped_and_title_only_documents_are_usable(local_data) -> None:
    rows = [
        {"doc_id": f"doc-{index}", "source_type": "wiki", "title": "", "content": ""}
        for index in range(30)
    ]
    rows += [
        {
            "doc_id": f"title-{index}",
            "source_type": "wiki",
            "title": f"Title {index}",
            "content": "",
        }
        for index in range(10)
    ]
    questions = [
        {
            "question_id": f"q{index}",
            "question_type": "basic",
            "source_types": ["wiki"],
            "question": "Question",
            "expected_doc_ids": ["doc-0"],
            "gold_answer": "",
            "answer_facts": [],
        }
        for index in range(5)
    ]
    directory, _ = local_data(rows, questions)
    prepare(directory, sample_size=8)
    documents = list(iter_documents(directory))
    assert len(documents) == 8
    assert next(document for document in documents if document.id == "doc-0").text == ""
    assert all(document.text == document.title for document in documents)
    assert all(document.id == "doc-0" or document.text for document in documents)


def test_corrupted_existing_file_is_refused_without_replacing_artifacts(local_data) -> None:
    directory, artifacts = local_data()
    (directory / "questions.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verification|checksum|size"):
        prepare(directory, sample_size=20)
    assert not (artifacts / "manifest.json").exists()
    assert not (directory / "sample.jsonl").exists()


def test_conflicting_artifacts_require_explicit_update(local_data) -> None:
    directory, artifacts = local_data()
    prepare(directory, sample_size=20)
    before = (artifacts / "manifest.json").read_bytes()
    sample_before = (directory / "sample.jsonl").read_bytes()
    with pytest.raises(ValueError, match="--update"):
        prepare(directory, sample_size=20, seed=1)
    assert (artifacts / "manifest.json").read_bytes() == before
    assert (directory / "sample.jsonl").read_bytes() == sample_before
    prepare(directory, sample_size=20, seed=1, update=True)
    assert (artifacts / "manifest.json").read_bytes() != before


def test_sample_cannot_drop_expected_documents(local_data) -> None:
    directory, _ = local_data()
    with pytest.raises(ValueError, match="expected"):
        prepare(directory, sample_size=1)


def test_document_text_preserves_parts_and_skips_empty_title(local_data) -> None:
    directory, _ = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    rows[0].update(title=" Title ", content=" Content ")
    rows[60].update(title="", content="Content only")
    directory, _ = local_data(rows)
    prepare(directory, sample_size=20)
    documents = {document.id: document for document in iter_documents(directory)}
    assert documents["chat-000"].text == " Title \n\n Content "
    assert documents["wiki-000"].text == "Content only"


def test_largest_remainder_breaks_equal_remainders_by_source_name(local_data) -> None:
    from evals.dataset.sampling import largest_remainder

    assert largest_remainder(5, {"c": 1, "b": 1, "a": 1}) == {"a": 2, "b": 2, "c": 1}


def test_documents_are_read_in_two_projected_batch_passes(local_data, monkeypatch) -> None:
    from evals.dataset import parquet

    directory, _ = local_data()
    original = pq.ParquetFile
    calls = []

    class TrackedFile:
        def __init__(self, path):
            self.path = path
            self.inner = original(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

        def iter_batches(self, *, batch_size, columns):
            calls.append((self.path.name, batch_size, columns))
            return self.inner.iter_batches(batch_size=batch_size, columns=columns)

    monkeypatch.setattr(parquet.pq, "ParquetFile", TrackedFile)
    prepare(directory, sample_size=20)
    document_calls = [
        (size, columns) for name, size, columns in calls if name == "documents.parquet"
    ]
    assert document_calls == [
        (4096, ["doc_id", "source_type"]),
        (4096, ["doc_id", "title", "content"]),
    ]


def test_repeated_filler_is_excluded_from_sampling_and_source_shares(local_data) -> None:
    directory, artifacts = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    # These repeated IDs would dominate quotas if their rows were counted.
    rows.extend(
        {"doc_id": "repeated-filler", "source_type": "other", "title": "Title", "content": str(i)}
        for i in range(200)
    )
    directory, _ = local_data(rows)
    description = prepare(directory, sample_size=20)
    documents = list(iter_documents(directory))
    assert len(documents) == len({document.id for document in documents}) == 20
    assert "repeated-filler" not in {document.id for document in documents}
    assert description.source_counts == {"chat": 12, "wiki": 8}
    assert description.repeated_ids == ["repeated-filler"]
    assert json.loads((artifacts / "manifest.json").read_text())["repeated_ids"] == [
        "repeated-filler"
    ]


def test_expected_repeat_is_merged_once_independently_of_row_order(local_data) -> None:
    directory, artifacts = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    rows.append(
        {
            "doc_id": "chat-000",
            "source_type": "chat",
            "title": "A first title",
            "content": "First text",
        }
    )
    directory, _ = local_data(rows)
    description = prepare(directory, sample_size=100)
    sample = (directory / "sample.jsonl").read_bytes()
    ids = (artifacts / "sample_ids.txt").read_bytes()
    documents = list(iter_documents(directory))
    merged = next(document for document in documents if document.id == "chat-000")
    assert merged.title == "A first title"
    assert merged.text == "A first title\n\nFirst text\n\nTitle 0\n\nContent chat 0"
    assert len(documents) == len({document.id for document in documents}) == 100
    assert description.source_counts == {"chat": 60, "wiki": 40}
    assert description.repeated_ids == ["chat-000"]
    reverse, _ = local_data(list(reversed(rows)), directory=directory / "reverse")
    prepare(reverse, sample_size=100, update=True)
    assert (reverse / "sample.jsonl").read_bytes() == sample
    assert (artifacts / "sample_ids.txt").read_bytes() == ids


def test_repeat_merging_orders_equal_titles_by_content_and_skips_empty_text(local_data) -> None:
    directory, _ = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    rows[0].update(title="", content="Z text")
    rows.extend(
        [
            {"doc_id": "chat-000", "source_type": "chat", "title": "", "content": "A text"},
            {"doc_id": "chat-000", "source_type": "chat", "title": "", "content": ""},
        ]
    )
    directory, _ = local_data(rows)
    prepare(directory, sample_size=20)
    document = next(doc for doc in iter_documents(directory) if doc.id == "chat-000")
    assert document.title == ""
    assert document.text == "A text\n\nZ text"


def test_expected_repeat_with_mixed_sources_is_refused_and_names_id(local_data) -> None:
    directory, artifacts = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    rows.append({"doc_id": "chat-000", "source_type": "wiki", "title": "Other", "content": "Text"})
    directory, _ = local_data(rows)
    with pytest.raises(ValueError, match="Mixed sources.*chat-000"):
        prepare(directory, sample_size=20)
    assert not (directory / "sample.jsonl").exists()
    assert not (artifacts / "manifest.json").exists()


def test_manifest_lists_every_repeat_including_mixed_source_filler(local_data) -> None:
    directory, artifacts = local_data()
    rows = pq.read_table(directory / "documents.parquet").to_pylist()
    rows.extend(
        [
            {"doc_id": "z-mixed", "source_type": "chat", "title": "One", "content": "Text"},
            {"doc_id": "z-mixed", "source_type": "wiki", "title": "Two", "content": "Text"},
            {"doc_id": "a-repeat", "source_type": "chat", "title": "One", "content": "Text"},
            {"doc_id": "a-repeat", "source_type": "chat", "title": "Two", "content": "Text"},
        ]
    )
    directory, _ = local_data(rows)
    result = prepare(directory, sample_size=20)
    assert result.repeated_ids == ["a-repeat", "z-mixed"]
    assert result.source_counts == {"chat": 12, "wiki": 8}
    assert (
        json.loads((artifacts / "manifest.json").read_text())["repeated_ids"] == result.repeated_ids
    )
    assert not set(result.repeated_ids) & {doc.id for doc in iter_documents(directory)}


def test_duplicate_question_ids_still_raise(local_data) -> None:
    directory, _ = local_data()
    rows = pq.read_table(directory / "questions.parquet").to_pylist()
    directory, _ = local_data(questions=[*rows, rows[0]])
    with pytest.raises(ValueError, match="Duplicate question IDs"):
        prepare(directory, sample_size=20)
