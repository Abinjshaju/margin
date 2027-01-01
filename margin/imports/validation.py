"""Upload field validation and canonical request hashing."""

from __future__ import annotations

import hashlib
import json
from urllib.parse import urlparse

from margin.access import SHARED_GROUP
from margin.errors import InvalidRequest
from margin.reading.formats import clean_filename

MAX_SOURCE_ID_CHARS = 500
MAX_SOURCE_URL_CHARS = 2000
MAX_IDEMPOTENCY_KEY_CHARS = 200
MAX_METADATA_KEYS = 20
MAX_METADATA_KEY_CHARS = 64
MAX_METADATA_VALUE_CHARS = 500


def require_safe_text(
    value: str,
    field: str,
    *,
    min_len: int = 1,
    max_len: int,
) -> None:
    if len(value) < min_len or len(value) > max_len:
        raise InvalidRequest(f"{field} must be between {min_len} and {max_len} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        raise InvalidRequest(f"{field} contains invalid control or surrogate characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequest(f"{field} is not valid UTF-8") from exc


def validate_metadata(metadata: dict[str, str] | None) -> None:
    if metadata is None:
        return
    if not isinstance(metadata, dict) or len(metadata) > MAX_METADATA_KEYS:
        raise InvalidRequest(f"metadata may contain at most {MAX_METADATA_KEYS} keys")
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise InvalidRequest("metadata keys must be strings")
        require_safe_text(key, "metadata key", min_len=1, max_len=MAX_METADATA_KEY_CHARS)
        if not isinstance(value, str):
            raise InvalidRequest("metadata values must be strings")
        require_safe_text(value, "metadata value", min_len=0, max_len=MAX_METADATA_VALUE_CHARS)


def validate_upload_fields(
    *,
    filename: str,
    source_id: str | None,
    source_url: str | None,
    metadata: dict[str, str] | None,
    idempotency_key: str | None,
) -> str:
    clean_name = clean_filename(filename)
    if source_id is not None:
        require_safe_text(source_id, "source_id", min_len=1, max_len=MAX_SOURCE_ID_CHARS)
    if source_url is not None:
        require_safe_text(source_url, "source_url", min_len=1, max_len=MAX_SOURCE_URL_CHARS)
        try:
            parsed = urlparse(source_url)
        except ValueError as exc:
            raise InvalidRequest("source_url is not a valid URL") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise InvalidRequest("source_url must be an http or https URL")
    if idempotency_key is not None:
        require_safe_text(
            idempotency_key, "Idempotency-Key", min_len=1, max_len=MAX_IDEMPOTENCY_KEY_CHARS
        )
    validate_metadata(metadata)
    return clean_name


def request_digest(
    *,
    file_sha256: bytes,
    filename: str,
    source_id: str | None,
    source_url: str | None,
    metadata: dict[str, str] | None,
    access: tuple[str, ...] = (SHARED_GROUP,),
) -> bytes:
    request: dict[str, object] = {
        "sha256": file_sha256.hex(),
        "filename": filename,
        "source_id": source_id,
        "source_url": source_url,
        "metadata": metadata,
    }
    # Left out for shared documents, so requests from before access groups keep their digest.
    if access != (SHARED_GROUP,):
        request["access"] = list(access)
    payload = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).digest()
