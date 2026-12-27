"""Record the public retrieval output with fixed data and no model calls.

Run with the repository's Python interpreter. This script works before and after
the search refactor; copy it to the old checkout to compare the same fixture.
"""

import asyncio
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("retrieval_golden.json")

TEXTS = [
    "Battery efficiency improved after thermal testing in the laboratory.",
    "Revenue reached 120 million and operating margin rose to 18 percent.",
    "The launch schedule moved to June after safety certification.",
    "Solar storage capacity doubled while battery costs declined.",
    "Factory safety training reduced incidents during the winter quarter.",
    "Revenue from solar systems reached 80 million this quarter.",
    "Thermal management protects battery cells during rapid charging.",
    "The factory expansion schedule targets completion in September.",
    "Ocean sensors measure salinity and transmit hourly readings.",
    "Sensor revenue grew after the launch of the offshore platform.",
    "Safety certification requires ocean trials and pressure testing.",
    "Operating margin fell as sensor production costs increased.",
]
VECTORS = [
    [1.0, 0.1, 0.2], [0.2, 1.0, 0.1], [0.4, 0.2, 0.8], [0.9, 0.4, 0.1],
    [0.5, 0.1, 0.8], [0.1, 0.9, 0.3], [0.8, 0.1, 0.4], [0.3, 0.3, 0.9],
    [0.1, 0.2, 1.0], [0.2, 0.8, 0.6], [0.4, 0.1, 0.9], [0.1, 1.0, 0.4],
]
CHUNKS = [
    {"text": text, "document_id": f"doc-{i // 4 + 1}",
     "filename": f"report-{i // 4 + 1}.pdf", "page": i % 4 + 1,
     "chunk_id": i % 4, "vector": VECTORS[i]}
    for i, text in enumerate(TEXTS)
]
QUESTIONS = [
    ("battery thermal efficiency", [1.0, 0.1, 0.3], "doc-1"),
    ("revenue operating margin", [0.1, 1.0, 0.2], "doc-1"),
    ("launch schedule safety", [0.4, 0.2, 0.9], "doc-2"),
    ("factory safety training", [0.5, 0.1, 1.0], "doc-2"),
    ("ocean sensor revenue", [0.1, 0.5, 1.0], "doc-3"),
    ("unmatched terminology", [0.6, 0.7, 0.8], "doc-3"),
]


class FakeCollection:
    metadata = {"hnsw:space": "cosine"}

    def __init__(self):
        self.rows = [dict(chunk) for chunk in CHUNKS]

    def count(self):
        return len(self.rows)

    def _filtered(self, where=None):
        return [row for row in self.rows if not where or row["document_id"] == where["document_id"]]

    @staticmethod
    def _metadata(row):
        return {key: row[key] for key in ("document_id", "filename", "page", "chunk_id")}

    def query(self, query_embeddings, n_results, include, where=None):
        vector = query_embeddings[0]

        def distance(row):
            other = row["vector"]
            dot = sum(a * b for a, b in zip(vector, other))
            norms = math.sqrt(sum(a * a for a in vector) * sum(b * b for b in other))
            return 1.0 - dot / norms

        rows = sorted(self._filtered(where), key=distance)[:n_results]
        return {"documents": [[row["text"] for row in rows]],
                "metadatas": [[self._metadata(row) for row in rows]],
                "distances": [[distance(row) for row in rows]]}

    def get(self, include, where=None):
        rows = self._filtered(where)
        return {"documents": [row["text"] for row in rows],
                "metadatas": [self._metadata(row) for row in rows]}


class FakeRanker:
    def rerank(self, request):
        terms = set(request.query.lower().split())
        results = [
            {**passage, "score": len(terms & set(passage["text"].lower().split())) / 5
             + (len(passage["text"]) % 11) / 1000}
            for passage in request.passages
        ]
        return sorted(results, key=lambda result: result["score"], reverse=True)


async def record_cases(config=None):
    from margin.services import retrieval

    vectors = {question: vector for question, vector, _ in QUESTIONS}
    embed = AsyncMock(side_effect=lambda question: vectors[question])
    cases = []
    with patch.object(retrieval, "get_chroma_collection", return_value=FakeCollection()), \
         patch.object(retrieval, "_embed_query", embed), \
         patch.object(retrieval, "get_flashrank_ranker", return_value=FakeRanker()):
        for question, _, scoped_document in QUESTIONS:
            for document_id in (None, scoped_document):
                for use_reranker in (False, True):
                    arguments = dict(question=question, k=5, document_id=document_id,
                                     use_reranker=use_reranker)
                    options = {"config": config} if config is not None else {}
                    items = await retrieval.retrieve_context(**arguments, **options)
                    cases.append({**arguments, "items": items})
    return cases


def main():
    # Chroma also has a dotenv loader; import it from an empty working directory.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.path.insert(0, str(ROOT))
    previous_directory = Path.cwd()
    with tempfile.TemporaryDirectory(prefix=".retrieval-golden-", dir=ROOT) as directory:
        try:
            os.chdir(directory)
            from margin.services.retrieval import retrieve_context

            config = None
            if "config" in inspect.signature(retrieve_context).parameters:
                from margin.services.search_config import RetrievalConfig

                config = RetrievalConfig.baseline()
            cases = asyncio.run(record_cases(config))
        finally:
            os.chdir(previous_directory)
    OUTPUT.write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Recorded {len(cases)} cases from 12 chunks and 6 questions in {OUTPUT}")


if __name__ == "__main__":
    main()
