"""Expand retrieved matches with neighbouring same-document passages within token budgets."""

from collections.abc import Callable

from margin.scope import SearchScope
from margin.services.records import Candidate
from margin.services.search.index import SearchIndex
from margin.services.tokens import count_tokens

DEFAULT_REGION_TOKENS = 3500
MAX_EXPANDED_MATCHES = 8
MIN_OVERLAP_CHARS = 20


def _overlap_length(left: str, right: str) -> int:
    max_overlap = min(len(left), len(right))
    if max_overlap < MIN_OVERLAP_CHARS:
        return 0
    for overlap in range(max_overlap, MIN_OVERLAP_CHARS - 1, -1):
        if left.endswith(right[:overlap]):
            return overlap
    return 0


def _merge_two_texts(left: str, right: str) -> str:
    overlap = _overlap_length(left, right)
    if overlap:
        return left + right[overlap:]
    if not left:
        return right
    if not right:
        return left
    return f"{left}\n\n{right}"


def _rank_by_passage(
    matches: list[Candidate],
) -> dict[tuple[str, int], tuple[int, Candidate]]:
    ranked: dict[tuple[str, int], tuple[int, Candidate]] = {}
    for rank, match in enumerate(matches):
        ranked.setdefault((match["version_id"], match["chunk_id"]), (rank, match))
    return ranked


def _best_page_match(
    page_chunks: list[Candidate],
    seed_match: Candidate,
    ranked_matches: dict[tuple[str, int], tuple[int, Candidate]],
) -> tuple[int, float]:
    version_id = seed_match["version_id"]
    included = [
        ranked_matches[(version_id, c["chunk_id"])]
        for c in page_chunks
        if (version_id, c["chunk_id"]) in ranked_matches
    ]
    if included:
        _, best = min(included, key=lambda pair: pair[0])
        return best["chunk_id"], best["score"]
    return page_chunks[0]["chunk_id"], seed_match["score"]


def _merge_region_pages(
    region_chunks: list[Candidate],
    seed_match: Candidate,
    ranked_matches: dict[tuple[str, int], tuple[int, Candidate]],
) -> list[Candidate]:
    by_page: dict[int, list[Candidate]] = {}
    for chunk in region_chunks:
        by_page.setdefault(chunk["page"], []).append(chunk)

    sources: list[Candidate] = []
    for page, page_chunks in by_page.items():
        merged_text = page_chunks[0]["text"]
        for chunk in page_chunks[1:]:
            merged_text = _merge_two_texts(merged_text, chunk["text"])
        chunk_id, score = _best_page_match(page_chunks, seed_match, ranked_matches)
        sources.append(
            {
                "document": seed_match["document"],
                "document_id": seed_match["document_id"],
                "version_id": seed_match["version_id"],
                "source_url": seed_match["source_url"],
                "page": page,
                "chunk_id": chunk_id,
                "score": score,
                "text": merged_text,
            }
        )
    return sources


def _trim_adjacent_overlap(
    region_sources: list[Candidate],
    doc_chunks: list[Candidate],
    left_idx: int,
    right_idx: int,
    seen_passages: set[tuple[str, int]],
) -> list[Candidate]:
    """Drop overlap on pages directly neighbouring an already-included chunk."""
    version_id = region_sources[0]["version_id"]
    if left_idx > 0:
        prev_chunk = doc_chunks[left_idx - 1]
        if (version_id, prev_chunk["chunk_id"]) in seen_passages and prev_chunk[
            "page"
        ] == region_sources[0]["page"]:
            overlap = _overlap_length(prev_chunk["text"], region_sources[0]["text"])
            if overlap:
                region_sources[0]["text"] = region_sources[0]["text"][overlap:].lstrip()
    if right_idx + 1 < len(doc_chunks):
        next_chunk = doc_chunks[right_idx + 1]
        if (version_id, next_chunk["chunk_id"]) in seen_passages and next_chunk[
            "page"
        ] == region_sources[-1]["page"]:
            overlap = _overlap_length(region_sources[-1]["text"], next_chunk["text"])
            if overlap:
                region_sources[-1]["text"] = region_sources[-1]["text"][
                    : len(region_sources[-1]["text"]) - overlap
                ].rstrip()
    return [src for src in region_sources if src["text"]]


def _region_token_count(
    region_chunks: list[Candidate],
    seed_match: Candidate,
    ranked_matches: dict[tuple[str, int], tuple[int, Candidate]],
) -> int:
    return sum(
        count_tokens(src["text"])
        for src in _merge_region_pages(region_chunks, seed_match, ranked_matches)
    )


def _grow_region(
    doc_chunks: list[Candidate],
    match_idx: int,
    seed_match: Candidate,
    seen_passages: set[tuple[str, int]],
    region_tokens: int,
    ranked_matches: dict[tuple[str, int], tuple[int, Candidate]],
) -> tuple[int, int]:
    version_id = seed_match["version_id"]
    left = match_idx
    right = match_idx
    while True:
        prev_ok = left > 0 and (version_id, doc_chunks[left - 1]["chunk_id"]) not in seen_passages
        next_ok = (
            right + 1 < len(doc_chunks)
            and (version_id, doc_chunks[right + 1]["chunk_id"]) not in seen_passages
        )
        if not prev_ok and not next_ok:
            break
        if prev_ok and next_ok:
            pick_left = (match_idx - (left - 1)) <= ((right + 1) - match_idx)
        else:
            pick_left = prev_ok
        cand_left, cand_right = (left - 1, right) if pick_left else (left, right + 1)
        candidate_slice = doc_chunks[cand_left : cand_right + 1]
        if _region_token_count(candidate_slice, seed_match, ranked_matches) > region_tokens:
            break
        left, right = cand_left, cand_right
    return left, right


def _build_region_options(
    doc_chunks: list[Candidate],
    match: Candidate,
    seen_passages: set[tuple[str, int]],
    region_tokens: int,
    ranked_matches: dict[tuple[str, int], tuple[int, Candidate]],
) -> tuple[list[Candidate], list[Candidate], list[Candidate], list[Candidate]]:
    match_idx = next(
        (i for i, chunk in enumerate(doc_chunks) if chunk["chunk_id"] == match["chunk_id"]),
        None,
    )
    if match_idx is None:
        fallback = _merge_region_pages([match], match, ranked_matches)
        return fallback, [match], fallback, [match]

    left_idx, right_idx = _grow_region(
        doc_chunks, match_idx, match, seen_passages, region_tokens, ranked_matches
    )
    region_chunks = doc_chunks[left_idx : right_idx + 1]
    shrunk_chunks = [doc_chunks[match_idx]]
    region_sources = _trim_adjacent_overlap(
        _merge_region_pages(region_chunks, match, ranked_matches),
        doc_chunks,
        left_idx,
        right_idx,
        seen_passages,
    )
    shrunk_sources = _trim_adjacent_overlap(
        _merge_region_pages(shrunk_chunks, match, ranked_matches),
        doc_chunks,
        match_idx,
        match_idx,
        seen_passages,
    )
    return region_sources, region_chunks, shrunk_sources, shrunk_chunks


async def expand_matches(
    matches: list[Candidate],
    scope: SearchScope,
    index: SearchIndex,
    fits: Callable[[list[Candidate]], bool],
    region_tokens: int = DEFAULT_REGION_TOKENS,
    max_matches: int = MAX_EXPANDED_MATCHES,
) -> list[Candidate]:
    """Expand matches with nearest neighbouring chunks per version within region/prompt budgets."""
    if not matches or max_matches < 1:
        return []
    ranked_matches = _rank_by_passage(matches)
    version_cache: dict[str, list[Candidate]] = {}
    seen_passages: set[tuple[str, int]] = set()
    sources: list[Candidate] = []
    accepted_matches = 0

    for match in matches:
        if accepted_matches >= max_matches:
            break
        version_id = match["version_id"]
        if (version_id, match["chunk_id"]) in seen_passages:
            continue
        if version_id not in version_cache:
            version_cache[version_id] = await index.document_chunks(scope, version_id)

        region_sources, region_chunks, shrunk_sources, shrunk_chunks = _build_region_options(
            version_cache[version_id], match, seen_passages, region_tokens, ranked_matches
        )
        if fits(sources + region_sources):
            chosen_sources, chosen_chunks = region_sources, region_chunks
        elif fits(sources + shrunk_sources):
            chosen_sources, chosen_chunks = shrunk_sources, shrunk_chunks
        elif not sources:
            sources.extend(shrunk_sources)
            break
        else:
            break

        sources.extend(chosen_sources)
        seen_passages.update((version_id, chunk["chunk_id"]) for chunk in chosen_chunks)
        # Neighbours may already hold all of this text; that must not use up a match.
        if chosen_sources:
            accepted_matches += 1

    return sources
