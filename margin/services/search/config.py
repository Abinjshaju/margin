"""Explicit switches for the existing retrieval pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalConfig:
    keyword: bool = True
    dense: bool = True
    rerank: bool = True
    candidate_k: int = 25
    chunking: str = "chars-4000"
    tokenizer: str = "whitespace"

    def __post_init__(self) -> None:
        if self.chunking != "chars-4000":
            raise ValueError(f"Unsupported chunking: {self.chunking}")
        if self.tokenizer != "whitespace":
            raise ValueError(f"Unsupported tokenizer: {self.tokenizer}")
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be positive")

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
