import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals.dataset import download
from evals.dataset.download import FileSpec, ensure_files


def spec_for(payload: bytes) -> FileSpec:
    return FileSpec(
        "questions.parquet",
        "data/questions/test.parquet",
        len(payload),
        hashlib.sha256(payload).hexdigest(),
    )


def test_missing_file_is_downloaded_to_partial_then_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"tiny synthetic test data"
    spec = spec_for(payload)
    network = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(download, "urlopen", network)
    ensure_files(tmp_path, [spec])
    assert (tmp_path / spec.name).read_bytes() == payload
    assert not (tmp_path / f"{spec.name}.part").exists()
    network.assert_called_once_with(spec.url, timeout=60)
    assert spec.url.startswith("https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench/")
    assert download.REVISION in spec.url


def test_bad_download_never_becomes_a_dataset_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = spec_for(b"expected")
    monkeypatch.setattr(download, "urlopen", Mock(return_value=BytesIO(b"corrupt!")))
    with pytest.raises(ValueError, match="Checksum"):
        ensure_files(tmp_path, [spec])
    assert not (tmp_path / spec.name).exists()
    assert not (tmp_path / f"{spec.name}.part").exists()


def test_existing_file_with_same_size_but_wrong_hash_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = spec_for(b"expected")
    (tmp_path / spec.name).write_bytes(b"corrupt!")
    network = Mock(side_effect=AssertionError("Never replace corrupt local files automatically"))
    monkeypatch.setattr(download, "urlopen", network)
    with pytest.raises(ValueError, match="Checksum"):
        ensure_files(tmp_path, [spec])
    assert (tmp_path / spec.name).read_bytes() == b"corrupt!"
    network.assert_not_called()


def test_verified_local_file_needs_no_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"expected"
    spec = spec_for(payload)
    (tmp_path / spec.name).write_bytes(payload)
    network = Mock(side_effect=AssertionError("Verified files must be reused"))
    monkeypatch.setattr(download, "urlopen", network)
    ensure_files(tmp_path, [spec])
    network.assert_not_called()
