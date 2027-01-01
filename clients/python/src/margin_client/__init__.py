"""Use a running Margin from Python: add documents, search them, get cited answers."""

from margin_client.client import Margin
from margin_client.errors import (
    ApiError,
    ImportFailed,
    ImportTimeout,
    MarginError,
    MarginUnreachable,
)
from margin_client.models import (
    Answer,
    Citation,
    Document,
    DocumentPage,
    Job,
    Library,
    Passage,
    Reason,
    SearchResult,
    Upload,
)
from margin_client.streaming import AnswerStream

__all__ = [
    "Answer",
    "AnswerStream",
    "ApiError",
    "Citation",
    "Document",
    "DocumentPage",
    "ImportFailed",
    "ImportTimeout",
    "Job",
    "Library",
    "Margin",
    "MarginError",
    "MarginUnreachable",
    "Passage",
    "Reason",
    "SearchResult",
    "Upload",
]
