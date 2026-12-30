import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from margin.services.records import Candidate
from margin.services.search import reranking


def _candidate(chunk_id: int, score: float = 0.5) -> Candidate:
    return {
        "text": f"Passage {chunk_id}",
        "document": "doc.pdf",
        "document_id": "doc-1",
        "version_id": "doc-1",
        "source_url": None,
        "page": chunk_id + 1,
        "chunk_id": chunk_id,
        "score": score,
    }


def test_scores_one_passage_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    scored: list[list[str]] = []

    def rerank(request):
        scored.append([passage["text"] for passage in request.passages])
        return [{**passage, "score": 0.5} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    candidates = [_candidate(i) for i in range(25)]

    items, status = asyncio.run(reranking.rerank_candidates("question", candidates, 25, True))

    assert status is True
    assert len(items) == 25
    assert scored == [[f"Passage {i}"] for i in range(25)]


def test_the_best_scores_come_first(monkeypatch: pytest.MonkeyPatch) -> None:
    scores_by_chunk = {
        0: 0.10,
        1: 0.90,
        2: 0.20,
        3: 0.40,
        4: 0.95,
        5: 0.30,
        6: 0.85,
    }

    def rerank(request):
        return [
            {**passage, "score": scores_by_chunk[int(passage["text"].split()[1])]}
            for passage in request.passages
        ]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    candidates = [_candidate(i) for i in range(7)]

    items, status = asyncio.run(reranking.rerank_candidates("question", candidates, 5, True))

    assert status is True
    assert [item["chunk_id"] for item in items] == [4, 1, 6, 3, 5]
    assert [item["score"] for item in items] == [0.95, 0.9, 0.85, 0.4, 0.3]


def test_one_rerank_runs_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    max_active = 0
    guard = threading.Lock()

    def rerank(request):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with guard:
            active -= 1
        return [{**passage, "score": 0.5} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))

    async def run_two() -> None:
        first = reranking.rerank_candidates("q1", [_candidate(i) for i in range(5)], 5, True)
        second = reranking.rerank_candidates("q2", [_candidate(i) for i in range(5)], 5, True)
        await asyncio.gather(first, second)

    asyncio.run(run_two())
    assert max_active == 1


def test_reranking_does_not_block_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_unblocked = threading.Event()

    def rerank(request):
        assert loop_unblocked.wait(timeout=2)
        return [{**passage, "score": 0.5} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))

    async def run() -> None:
        task = asyncio.create_task(
            reranking.rerank_candidates("q", [_candidate(i) for i in range(4)], 4, True)
        )
        await asyncio.sleep(0)
        loop_unblocked.set()
        items, status = await task
        assert status is True
        assert len(items) == 4

    asyncio.run(run())
    assert loop_unblocked.is_set()


def test_failure_at_the_third_passage_returns_fused_order_and_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def rerank(request):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("third passage failed")
        return [{**passage, "score": 0.9} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    candidates = [_candidate(i, score=1.0 - i * 0.01) for i in range(10)]

    items, status = asyncio.run(reranking.rerank_candidates("q", candidates, 5, True))

    assert status is False
    assert [item["chunk_id"] for item in items] == [0, 1, 2, 3, 4]


def test_cancelled_rerank_does_not_let_another_run_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_entered = threading.Event()
    release_first = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0
    seen_queries: list[str] = []

    def rerank(request):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
            seen_queries.append(request.query)
        if request.query == "q1":
            first_entered.set()
            assert release_first.wait(timeout=5)
        with guard:
            active -= 1
        return [{**passage, "score": 0.5} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    cands = [_candidate(i) for i in range(4)]

    async def run() -> None:
        task1 = asyncio.create_task(reranking.rerank_candidates("q1", cands, 4, True))
        while not first_entered.is_set():
            await asyncio.sleep(0)

        task2 = asyncio.create_task(reranking.rerank_candidates("q2", cands, 4, True))
        task3 = asyncio.create_task(reranking.rerank_candidates("q3", cands, 4, True))
        await asyncio.sleep(0)

        task1.cancel()
        task3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task1
        with pytest.raises(asyncio.CancelledError):
            await task3

        # q1 is still running in the worker thread, so q2 must not have started yet.
        assert seen_queries == ["q1"]
        assert active == 1

        release_first.set()
        items, status = await task2
        assert status is True
        assert len(items) == 4

    asyncio.run(run())
    assert max_active == 1
    assert seen_queries == ["q1"] * 4 + ["q2"] * 4  # one call per passage


def test_reranking_works_from_two_event_loops_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_entered = threading.Event()
    release_first = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0

    def rerank(request):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        if not first_entered.is_set():
            first_entered.set()
            assert release_first.wait(timeout=5)
        with guard:
            active -= 1
        return [{**passage, "score": 0.5} for passage in request.passages]

    monkeypatch.setattr(reranking, "get_flashrank_ranker", lambda: SimpleNamespace(rerank=rerank))
    cands = [_candidate(i) for i in range(4)]
    outcomes: list[tuple[int, bool | None]] = []

    def worker(query: str) -> None:
        items, status = asyncio.run(reranking.rerank_candidates(query, cands, 4, True))
        with guard:
            outcomes.append((len(items), status))

    t1 = threading.Thread(target=worker, args=("q1",))
    t2 = threading.Thread(target=worker, args=("q2",))
    t1.start()
    assert first_entered.wait(timeout=5)
    t2.start()
    release_first.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert outcomes == [(4, True), (4, True)]
    assert max_active == 1
