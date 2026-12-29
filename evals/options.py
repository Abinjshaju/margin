"""Validated immutable options shared by evaluation entry points and stages."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from evals.config import DEFAULT_DATA_DIR
from evals.setups import SETUPS
from margin.services.search import RetrievalConfig
from margin.services.search.config import TokenizerMode


@dataclass(frozen=True)
class RunOptions:
    setups: tuple[str, ...] = tuple(SETUPS)
    split: Literal["tuning", "heldout"] = "tuning"
    variant: str = "baseline"
    max_cost: float = 0.0
    data_dir: Path = DEFAULT_DATA_DIR
    limit_documents: int | None = None
    limit_questions: int | None = None
    chunking: str = "chars-4000"
    tokenizer: TokenizerMode = "whitespace"
    passages: int = 5
    expand: bool = False
    steps: bool = False
    questions: Literal["first", "unused"] = "first"

    def __post_init__(self) -> None:
        _ = self.retrieval_config
        if not self.setups or len(set(self.setups)) != len(self.setups):
            raise ValueError("Select unique known setups")
        if any(name not in SETUPS for name in self.setups):
            raise ValueError("Select unique known setups")
        if self.split not in {"tuning", "heldout"} or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", self.variant
        ):
            raise ValueError("Invalid split or variant name")
        if self.questions not in {"first", "unused"}:
            raise ValueError("questions must be 'first' or 'unused'")
        if self.questions == "unused" and self.split != "heldout":
            raise ValueError("questions='unused' is allowed only with split='heldout'")
        if any(
            limit is not None and limit < 1
            for limit in (self.limit_documents, self.limit_questions)
        ):
            raise ValueError("Run limits must be positive")
        if not 1 <= self.passages <= 25:
            raise ValueError("passages must be between 1 and 25")

    @property
    def retrieval_config(self) -> RetrievalConfig:
        return RetrievalConfig(
            chunking=self.chunking,
            tokenizer=self.tokenizer,
            expand=self.expand,
            steps=self.steps,
        )

    @property
    def partial(self) -> bool:
        return self.limit_documents is not None or self.limit_questions is not None

    def settings(self) -> dict[str, Any]:
        # Filesystem locations are deliberately excluded from portable provenance.
        data: dict[str, Any] = {
            "setup_names": list(self.setups),
            "split": self.split,
            "variant": self.variant,
            "max_cost": self.max_cost,
            "limit_documents": self.limit_documents,
            "limit_questions": self.limit_questions,
            "chunking": self.chunking,
            "tokenizer": self.tokenizer,
            "expand": self.expand,
            "steps": self.steps,
            "partial": self.partial,
        }
        if self.questions == "unused":
            data["questions"] = "unused"
        return data
