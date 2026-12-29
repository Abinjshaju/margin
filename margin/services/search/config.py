"""Explicit switches for the existing retrieval pipeline."""

from dataclasses import dataclass
from typing import ClassVar, Literal

TokenizerMode = Literal["whitespace", "normalized"]


@dataclass(frozen=True)
class RetrievalConfig:
    CHUNKING_OPTIONS: ClassVar[tuple[str, ...]] = ("chars-4000", "tokens-256", "tokens-384")

    TOKENIZER_OPTIONS: ClassVar[tuple[TokenizerMode, ...]] = ("whitespace", "normalized")

    keyword: bool = True
    dense: bool = True
    rerank: bool = True
    expand: bool = False
    steps: bool = False
    candidate_k: int = 25
    chunking: str = "chars-4000"
    tokenizer: TokenizerMode = "whitespace"

    def __post_init__(self) -> None:
        if self.chunking not in self.CHUNKING_OPTIONS:
            raise ValueError(f"Unsupported chunking: {self.chunking}")
        if self.tokenizer not in self.TOKENIZER_OPTIONS:
            raise ValueError(f"Unsupported tokenizer: {self.tokenizer}")
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be positive")

    @property
    def token_limit(self) -> int | None:
        return int(self.chunking.split("-")[1]) if self.chunking.startswith("tokens-") else None

    @classmethod
    def baseline(cls) -> "RetrievalConfig":
        return cls(
            keyword=True,
            dense=True,
            rerank=True,
            candidate_k=25,
            chunking="chars-4000",
            tokenizer="whitespace",
        )

    @classmethod
    def app_default(cls) -> "RetrievalConfig":
        return cls(
            keyword=True,
            dense=True,
            rerank=True,
            expand=True,
            steps=True,
            candidate_k=25,
            chunking="chars-4000",
            tokenizer="whitespace",
        )
