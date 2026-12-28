# Stage 1 Retrieval Quality Evaluation

> **Caveat:** These results use 20,000 sampled documents from EnterpriseRAG-Bench, which is easier than the full 500,000-document corpus; scores are not comparable with the public leaderboard.

## Summary

- **Tested:** 4 tuning candidate changes and held-out runs.
- **Kept in app (`RetrievalConfig.app_default()`):** `chars-4000 + whitespace`.
- **Held-out outcome:** Held-out final results are not measured yet.
- **Speed:** With identical settings (chars-4000, whitespace), reusing the in-memory BM25 keyword index reduced tuning P50 total latency from 5389.8 ms (baseline-tuning) to 1292.8 ms (baseline-cached-tuning).

## Selection Rule and All Tried Changes

The search rule was set first: choose tuning candidates by higher full-search (`hybrid-rerank`) nDCG@10 with Recall@5 not falling by more than 0.01. After a first look at held-out answers, an answer rule was added before the next held-out run: keep a candidate only if it produced at least as many correct answers as the baseline with completeness not clearly lower. In our internal check no tested option met that rule, so the baseline settings remain the app default; public grades are pending.

All tuning variants tested (`hybrid-rerank`, 188 scorable tuning questions):
- `baseline-tuning` (`chars-4000`, `whitespace`): reference baseline.
- `normalized-tuning` (`chars-4000`, `normalized`): nDCG@10 -0.0044 [-0.0262, +0.0183] (no clear change); Recall@5 +0.0156 [-0.0121, +0.0447] (no clear improvement).
- `tokens384-tuning` (`tokens-384`, `whitespace`): nDCG@10 +0.0039 [-0.0395, +0.0472] (no clear improvement); Recall@5 +0.0087 [-0.0400, +0.0575] (no clear improvement).
- `tokens256-tuning` (`tokens-256`, `whitespace`): nDCG@10 -0.0258 [-0.0649, +0.0126] (no clear change); Recall@5 -0.0151 [-0.0617, +0.0325] (no clear change).
- `tokens384-normalized-tuning` (`tokens-384`, `normalized`): nDCG@10 +0.0143 [-0.0305, +0.0589] (no clear improvement); Recall@5 +0.0131 [-0.0397, +0.0660] (no clear improvement).

## Tuning Results

Passage Recall@5 is the share of expected documents found in the first 5 returned passages (with repeats counted), matching the 5 passages sent to the answer model.

| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-tuning | chars-4000 | whitespace | 188 | 0.7605 | not measured yet | 0.8501 | 0.7518 | 0.7447 |
| normalized-tuning | chars-4000 | normalized | 188 | 0.7761 | not measured yet | 0.8772 | 0.7418 | 0.7403 |
| tokens384-tuning | tokens-384 | whitespace | 188 | 0.7693 | not measured yet | 0.8566 | 0.7517 | 0.7486 |
| tokens256-tuning | tokens-256 | whitespace | 188 | 0.7454 | not measured yet | 0.8140 | 0.7228 | 0.7189 |
| tokens384-normalized-tuning | tokens-384 | normalized | 188 | 0.7736 | not measured yet | 0.8794 | 0.7567 | 0.7590 |

### Tuning Paired Differences vs Baseline (`hybrid-rerank`, 95% bootstrap CI)

| Variant | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| normalized-tuning | +0.0156 [-0.0121, +0.0447] (no clear improvement) | not measured yet | +0.0271 [-0.0012, +0.0571] (no clear improvement) | -0.0100 [-0.0345, +0.0154] (no clear change) | -0.0044 [-0.0262, +0.0183] (no clear change) |
| tokens384-tuning | +0.0087 [-0.0400, +0.0575] (no clear improvement) | not measured yet | +0.0065 [-0.0316, +0.0438] (no clear improvement) | -0.0000 [-0.0480, +0.0475] (within rebuild variation) | +0.0039 [-0.0395, +0.0472] (no clear improvement) |
| tokens256-tuning | -0.0151 [-0.0617, +0.0325] (no clear change) | not measured yet | -0.0361 [-0.0759, +0.0024] (no clear change) | -0.0289 [-0.0729, +0.0136] (no clear change) | -0.0258 [-0.0649, +0.0126] (no clear change) |
| tokens384-normalized-tuning | +0.0131 [-0.0397, +0.0660] (no clear improvement) | not measured yet | +0.0293 [-0.0134, +0.0721] (no clear improvement) | +0.0050 [-0.0430, +0.0529] (no clear improvement) | +0.0143 [-0.0305, +0.0589] (no clear improvement) |

## Chroma Approximate Index Variance

Rebuilding Chroma's approximate HNSW index changes scores slightly even with identical settings (`chars-4000`, `whitespace`): `baseline-tuning` (`recall@5=0.7605`, `mrr@10=0.7518`, `ndcg@10=0.7447`) vs `baseline-cached-tuning` (`recall@5=0.7659`, `mrr@10=0.7529`, `ndcg@10=0.7470`, absolute rebuild difference `recall@5=0.0053`, `ndcg@10=0.0022`).
The 95% confidence intervals cover the choice of questions, not rebuild variation, so a difference no larger than the measured rebuild difference for that metric should not be trusted even when its interval excludes zero (labelled `within rebuild variation`).

## Dataset Repeated Document IDs

The dataset contains 4 repeated document IDs (dsid_6df52fdb96ae4edcb76464738bca3340, dsid_8a0c5430bac64f8da21c2cee5a7f4df5, dsid_f292876dbb47462d85997383af306490, dsid_feb1e9063ebb4947bb4f935393c01f0f). Repeated filler IDs are excluded from sampling and source shares; expected repeats count once after sorting rows by `(title, content)` and joining nonempty texts with a blank line.

## Held-Out Results

| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-heldout | chars-4000 | whitespace | 282 | 0.7441 | not measured yet | 0.8285 | 0.7210 | 0.7163 |

### Held-Out Scores by Question Type — Baseline (`baseline-heldout`)

Small question-type groups have wider uncertainty and are noisy.

| Type | Questions | Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic | 105 | 0.8952 | 0.9238 | 0.8183 | 0.8445 |
| completeness | 12 | 0.5014 | 0.7042 | 0.8194 | 0.6369 |
| conflicting_info | 12 | 0.7500 | 0.9167 | 0.8125 | 0.7616 |
| constrained | 18 | 0.8889 | 0.9722 | 0.8657 | 0.8255 |
| intra_document_reasoning | 24 | 0.9583 | 0.9583 | 0.8833 | 0.9020 |
| miscellaneous | 12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| project_related | 24 | 0.7013 | 0.9032 | 0.9583 | 0.7983 |
| semantic | 75 | 0.4400 | 0.5733 | 0.3470 | 0.3850 |

- `final-heldout`: not measured yet.
- Held-out paired bootstrap comparison (`baseline-vs-final-heldout`): not measured yet.

## Speed per Step

P50 / P95 latency in milliseconds (`hybrid-rerank`), with embedding time in its own column. Speeds are only comparable between runs with the same keyword-index reuse setting. Runs without BM25 reuse: `baseline-tuning`, `normalized-tuning`, `tokens384-tuning`, `tokens256-tuning`, `baseline-heldout`. Runs with in-memory BM25 reuse: `baseline-cached-tuning`, `tokens384-normalized-tuning`.

| Run | Split | Machine | Keyword Index Reused | Embedding (ms) | Dense (ms) | Keyword (ms) | Fusion (ms) | Rerank (ms) | Total (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-tuning | tuning | Apple M2 Pro (16 GB) | no | 43.0 / 51.0 | 5.1 / 6.8 | 4377.4 / 4470.2 | 0.0 / 0.1 | 960.6 / 976.8 | 5389.8 / 5485.6 |
| normalized-tuning | tuning | Apple M2 Pro (16 GB) | no | 43.0 / 51.0 | 6.7 / 8.5 | 10014.9 / 10128.4 | 0.0 / 0.1 | 961.4 / 976.6 | 11032.3 / 11141.1 |
| tokens384-tuning | tuning | Apple M2 Pro (16 GB) | no | 45.1 / 53.8 | 9.9 / 12.8 | 5967.4 / 6251.6 | 0.0 / 0.1 | 726.3 / 750.8 | 6752.3 / 7062.1 |
| tokens256-tuning | tuning | Apple M2 Pro (16 GB) | no | 45.4 / 52.0 | 10.8 / 13.3 | 7013.3 / 7393.1 | 0.0 / 0.1 | 448.9 / 468.3 | 7528.0 / 7918.7 |
| baseline-cached-tuning | tuning | Apple M2 Pro (16 GB) | yes | 37.8 / 46.0 | 4.0 / 5.9 | 279.3 / 359.4 | 0.0 / 0.0 | 960.7 / 969.8 | 1292.8 / 1358.7 |
| tokens384-normalized-tuning | tuning | Apple M2 Pro (16 GB) | yes | 40.9 / 47.7 | 9.6 / 14.6 | 730.8 / 900.4 | 0.0 / 0.0 | 721.3 / 742.9 | 1516.0 / 1696.7 |
| baseline-heldout | heldout | Apple M2 Pro (16 GB) | no | 43.6 / 48.8 | 4.8 / 5.5 | 4138.7 / 4314.4 | 0.0 / 0.1 | 960.9 / 970.7 | 5155.7 / 5330.8 |
| final-heldout | heldout | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |

## Held-Out Answers, Judge Grades, and Human Agreement

Price table: OpenAI API pricing (https://openai.com/api/pricing/, date: not set, status: price not set; rates per 1M tokens: embedding input=price not set/1M; answer input=price not set/1M, output=price not set/1M; judge input=price not set/1M, output=price not set/1M).

- **Baseline answers (`baseline-answers`):** not measured yet.
- **Final answers (`final-answers`):** not measured yet.

- **Blinded judge grades (`baseline-vs-final-grades`):** not measured yet.

- **Human agreement (`baseline-vs-final-agreement`):** not measured yet.
