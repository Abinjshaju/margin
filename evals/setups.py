"""The four fixed 25-candidate comparisons."""

from dataclasses import replace

from margin.services.search import RetrievalConfig

SETUPS = {
    "keyword": replace(RetrievalConfig.baseline(), dense=False, rerank=False),
    "dense": replace(RetrievalConfig.baseline(), keyword=False, rerank=False),
    "hybrid": replace(RetrievalConfig.baseline(), rerank=False),
    "hybrid-rerank": RetrievalConfig.baseline(),
}


def select_setups(value: str) -> list[str]:
    names = list(SETUPS) if value == "all" else value.split(",")
    if not names or len(set(names)) != len(names) or any(name not in SETUPS for name in names):
        raise ValueError(f"setups must be all or unique names from {', '.join(SETUPS)}")
    return names


def configured_setups(config: RetrievalConfig) -> dict[str, RetrievalConfig]:
    return {
        name: replace(setup, chunking=config.chunking, tokenizer=config.tokenizer)
        for name, setup in SETUPS.items()
    }
