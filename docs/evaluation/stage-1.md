# Stage 1 Retrieval Quality Evaluation

> **Caveat:** These results use 20,000 sampled documents from EnterpriseRAG-Bench, which is easier than the full 500,000-document corpus; scores are not comparable with the public leaderboard.

## Summary

- **Tested:** 4 tuning candidate changes and held-out runs.
- **Kept at the end of Stage 1 (original pipeline, `RetrievalConfig.baseline()`):** `chars-4000 + whitespace`. The app's default has since changed to search in steps with the text around each match, and its public held-out test has not run yet.
- **Held-out outcome:** Across both index builds, clear held-out search gains held for: recall@5, recall@25 (recall@5 only narrowly excludes zero in the second build; mrr@10, ndcg@10 cleared only in the first build); see answer-grade section below.
- **Speed:** With identical settings (chars-4000, whitespace), reusing the in-memory BM25 keyword index reduced tuning P50 total latency from 5389.8 ms (first-build/baseline-tuning) to 1292.8 ms (first-build/baseline-cached-tuning).

## Selection Rule and All Tried Changes

1) First index build: tuning and held-out searches ran, plus 100 held-out answers for baseline and `tokens-384 + normalized` (5 passages). The search rule was set first: choose tuning candidates by higher full-search (`hybrid-rerank`) nDCG@10 with Recall@5 not falling by more than 0.01. 2) A private early read of those first held-out answers showed the 5-passage short chunks did worse, so held-out questions had been looked at once. 3) Three setups were then answered on 100 tuning questions (`baseline`, `normalized`, and `tokens-384 + normalized` with 12 passages); a private judge (Codex) chose `tokens-384 + normalized` with 12 passages on tuning. 4) Before running it on held-out questions, an answer rule was added: keep a candidate only if it gets at least as many held-out answers right as the baseline with completeness not clearly lower. It did not pass in our internal check, so the baseline settings (`chars-4000`, `whitespace`) remained the default at the end of Stage 1 (the original pipeline); public grades are reported below. 5) Second index build: every search run was repeated with the five-passage score (`passage_recall@5`).

All tuning variants tested (`hybrid-rerank`, 188 scorable tuning questions):
- `baseline-tuning` (`chars-4000`, `whitespace`): reference baseline.
- `normalized-tuning` (`chars-4000`, `normalized`): nDCG@10 -0.0046 [-0.0261, +0.0173] (no clear change); Recall@5 +0.0103 [-0.0195, +0.0407] (no clear improvement).
- `tokens384-tuning` (`tokens-384`, `whitespace`): nDCG@10 -0.0067 [-0.0515, +0.0383] (no clear change); Recall@5 -0.0019 [-0.0533, +0.0488] (within rebuild variation).
- `tokens256-tuning` (`tokens-256`, `whitespace`): nDCG@10 -0.0271 [-0.0666, +0.0119] (no clear change); Recall@5 -0.0205 [-0.0688, +0.0281] (no clear change).
- `tokens384-normalized-tuning` (`tokens-384`, `normalized`): nDCG@10 +0.0075 [-0.0370, +0.0519] (no clear improvement); Recall@5 +0.0131 [-0.0397, +0.0657] (no clear improvement).

## Tuning Results

Passage Recall@5 is the share of expected documents found in the first 5 raw retrieved passages (with repeats counted). It matches the 5-passage answer runs only; 12-passage runs receive additional context, and this metric is not their full-context coverage or an answer-quality score.

| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-tuning | chars-4000 | whitespace | 188 | 0.7659 | 0.7610 | 0.8554 | 0.7529 | 0.7469 |
| normalized-tuning | chars-4000 | normalized | 188 | 0.7761 | 0.7651 | 0.8772 | 0.7444 | 0.7423 |
| tokens384-tuning | tokens-384 | whitespace | 188 | 0.7640 | 0.7517 | 0.8460 | 0.7423 | 0.7403 |
| tokens256-tuning | tokens-256 | whitespace | 188 | 0.7454 | 0.7234 | 0.8247 | 0.7242 | 0.7198 |
| tokens384-normalized-tuning | tokens-384 | normalized | 188 | 0.7789 | 0.7643 | 0.8741 | 0.7505 | 0.7544 |

### Tuning Paired Differences vs Baseline (`hybrid-rerank`, 95% bootstrap CI)

| Variant | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| normalized-tuning | +0.0103 [-0.0195, +0.0407] (no clear improvement) | +0.0041 [-0.0275, +0.0359] (no clear improvement) | +0.0218 [-0.0048, +0.0500] (no clear improvement) | -0.0085 [-0.0328, +0.0161] (no clear change) | -0.0046 [-0.0261, +0.0173] (no clear change) |
| tokens384-tuning | -0.0019 [-0.0533, +0.0488] (within rebuild variation) | -0.0093 [-0.0598, +0.0420] (no clear change) | -0.0094 [-0.0517, +0.0310] (no clear change) | -0.0106 [-0.0596, +0.0384] (no clear change) | -0.0067 [-0.0515, +0.0383] (no clear change) |
| tokens256-tuning | -0.0205 [-0.0688, +0.0281] (no clear change) | -0.0376 [-0.0850, +0.0105] (no clear change) | -0.0308 [-0.0690, +0.0068] (no clear change) | -0.0287 [-0.0728, +0.0141] (no clear change) | -0.0271 [-0.0666, +0.0119] (no clear change) |
| tokens384-normalized-tuning | +0.0131 [-0.0397, +0.0657] (no clear improvement) | +0.0033 [-0.0479, +0.0549] (no clear improvement) | +0.0187 [-0.0245, +0.0617] (no clear improvement) | -0.0024 [-0.0502, +0.0456] (no clear change) | +0.0075 [-0.0370, +0.0519] (no clear improvement) |

## Chroma Approximate Index Variance

Rebuilding Chroma's approximate HNSW index changes scores slightly even with identical settings (`chars-4000`, `whitespace`), measured across the two index builds:

- **Tuning:** `first-build/baseline-tuning` (`recall@5=0.7605`, `mrr@10=0.7518`, `ndcg@10=0.7447`) vs `second-build/baseline-tuning` (`recall@5=0.7659`, `mrr@10=0.7529`, `ndcg@10=0.7469`, absolute rebuild difference `recall@5=0.0053`, `recall@25=0.0053`, `mrr@10=0.0012`, `ndcg@10=0.0022`).
- **Held-out:** `first-build/baseline-heldout` (`recall@5=0.7441`, `mrr@10=0.7210`, `ndcg@10=0.7163`) vs `second-build/baseline-heldout` (`recall@5=0.7512`, `mrr@10=0.7284`, `ndcg@10=0.7236`, absolute rebuild difference `recall@5=0.0071`, `recall@25=0.0035`, `mrr@10=0.0074`, `ndcg@10=0.0073`).

The 95% confidence intervals cover the choice of questions, not rebuild variation, so a difference no larger than the measured rebuild difference for that metric should not be trusted even when its interval excludes zero (labelled `within rebuild variation`).

## Dataset Repeated Document IDs

The dataset contains 4 repeated document IDs (dsid_6df52fdb96ae4edcb76464738bca3340, dsid_8a0c5430bac64f8da21c2cee5a7f4df5, dsid_f292876dbb47462d85997383af306490, dsid_feb1e9063ebb4947bb4f935393c01f0f). Repeated filler IDs are excluded from sampling and source shares; expected repeats count once after sorting rows by `(title, content)` and joining nonempty texts with a blank line.

## Held-Out Results

| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build 1: baseline-heldout | chars-4000 | whitespace | 282 | 0.7441 | not measured yet | 0.8285 | 0.7210 | 0.7163 |
| Build 1: final-heldout | tokens-384 | normalized | 282 | 0.7900 | not measured yet | 0.8832 | 0.7612 | 0.7601 |
| Build 2: baseline-heldout | chars-4000 | whitespace | 282 | 0.7512 | 0.7434 | 0.8320 | 0.7284 | 0.7236 |
| Build 2: final-heldout | tokens-384 | normalized | 282 | 0.7881 | 0.7658 | 0.8825 | 0.7520 | 0.7523 |

Paired `baseline` vs `final` held-out (`hybrid-rerank`, 95% bootstrap CI, both index builds):

| Metric | Build 1 | Build 2 | Clear in Both Builds? |
| --- | --- | --- | --- |
| `recall@5` | +0.0459 [+0.0097, +0.0836] (clear improvement) | +0.0369 [+0.0003, +0.0741] (clear improvement) | yes |
| `recall@25` | +0.0547 [+0.0236, +0.0874] (clear improvement) | +0.0504 [+0.0202, +0.0825] (clear improvement) | yes |
| `mrr@10` | +0.0403 [+0.0070, +0.0751] (clear improvement) | +0.0236 [-0.0091, +0.0573] (no clear improvement) | no |
| `ndcg@10` | +0.0438 [+0.0131, +0.0765] (clear improvement) | +0.0286 [-0.0014, +0.0597] (no clear improvement) | no |
| `passage_recall@5` | not measured yet | +0.0225 [-0.0141, +0.0593] (no clear improvement) | no (measured in Build 2 only) |

Gains that stay clear in both builds: `recall@5`, `recall@25` (`recall@5` only narrowly excludes zero in Build 2: its lower 95% CI bound is smaller than the measured rebuild difference).

### Held-Out Scores by Retrieval Setup (Build 2)

| Run | Chunking | Tokenizer | Questions | Recall@5 | Passage Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-heldout (keyword) | chars-4000 | whitespace | 282 | 0.6436 | 0.6354 | 0.7308 | 0.6028 | 0.5975 |
| baseline-heldout (dense) | chars-4000 | whitespace | 282 | 0.6557 | 0.6472 | 0.7462 | 0.6327 | 0.6268 |
| baseline-heldout (hybrid) | chars-4000 | whitespace | 282 | 0.7345 | 0.7281 | 0.8320 | 0.6573 | 0.6700 |
| baseline-heldout (hybrid-rerank) | chars-4000 | whitespace | 282 | 0.7512 | 0.7434 | 0.8320 | 0.7284 | 0.7236 |
| final-heldout (keyword) | tokens-384 | normalized | 282 | 0.7250 | 0.7155 | 0.8375 | 0.7048 | 0.7075 |
| final-heldout (dense) | tokens-384 | normalized | 282 | 0.6341 | 0.6068 | 0.7213 | 0.6012 | 0.5994 |
| final-heldout (hybrid) | tokens-384 | normalized | 282 | 0.7647 | 0.7342 | 0.8825 | 0.7000 | 0.7143 |
| final-heldout (hybrid-rerank) | tokens-384 | normalized | 282 | 0.7881 | 0.7658 | 0.8825 | 0.7520 | 0.7523 |

### Held-Out Scores by Question Type — Baseline (`baseline-heldout`, Build 2)

Small question-type groups have wider uncertainty and are noisy.

| Type | Questions | Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic | 105 | 0.9143 | 0.9333 | 0.8358 | 0.8602 |
| completeness | 12 | 0.5014 | 0.7042 | 0.8287 | 0.6444 |
| conflicting_info | 12 | 0.7500 | 0.9167 | 0.8125 | 0.7616 |
| constrained | 18 | 0.8889 | 0.9722 | 0.8657 | 0.8255 |
| intra_document_reasoning | 24 | 0.9583 | 0.9583 | 0.8833 | 0.9020 |
| miscellaneous | 12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| project_related | 24 | 0.7013 | 0.9032 | 0.9583 | 0.7983 |
| semantic | 75 | 0.4400 | 0.5733 | 0.3491 | 0.3894 |

### Held-Out Scores by Question Type — Final (`final-heldout`, Build 2)

Small question-type groups have wider uncertainty and are noisy.

| Type | Questions | Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic | 105 | 0.9048 | 0.9429 | 0.8236 | 0.8521 |
| completeness | 12 | 0.4917 | 0.8132 | 0.7667 | 0.6450 |
| conflicting_info | 12 | 0.8750 | 1.0000 | 0.9583 | 0.8872 |
| constrained | 18 | 0.8889 | 0.9722 | 0.8833 | 0.8341 |
| intra_document_reasoning | 24 | 0.9583 | 0.9583 | 0.8889 | 0.9067 |
| miscellaneous | 12 | 1.0000 | 1.0000 | 0.9583 | 0.9692 |
| project_related | 24 | 0.6605 | 0.8998 | 0.9583 | 0.7859 |
| semantic | 75 | 0.5867 | 0.7200 | 0.4420 | 0.4935 |

## Speed per Step

P50 / P95 latency in milliseconds (`hybrid-rerank`), with embedding time in its own column. Speeds are only comparable between runs with the same keyword-index reuse setting. Runs without BM25 reuse: `first-build/baseline-tuning`. Runs with in-memory BM25 reuse: `baseline-tuning`, `normalized-tuning`, `tokens384-tuning`, `tokens256-tuning`, `tokens384-normalized-tuning`, `baseline-heldout`, `final-heldout`, `first-build/baseline-cached-tuning`.

The app as it was before Stage 1 could not run keyword search on this corpus: reading every passage at once exceeded a SQLite limit. Every run here, the baseline included, has the fix, which reads passages in batches without changing their order.

| Run | Split | Machine | Keyword Index Reused | Embedding (ms) | Dense (ms) | Keyword (ms) | Fusion (ms) | Rerank (ms) | Total (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-tuning | tuning | Apple M2 Pro (16 GB) | yes | 38.4 / 45.7 | 10.9 / 14.0 | 275.8 / 356.9 | 0.0 / 0.1 | 962.8 / 1006.3 | 1297.6 / 1378.9 |
| normalized-tuning | tuning | Apple M2 Pro (16 GB) | yes | 37.6 / 44.2 | 3.1 / 3.5 | 301.4 / 372.7 | 0.0 / 0.0 | 959.8 / 968.9 | 1307.0 / 1380.2 |
| tokens384-tuning | tuning | Apple M2 Pro (16 GB) | yes | 35.3 / 40.9 | 3.4 / 4.1 | 639.0 / 826.4 | 0.0 / 0.0 | 718.8 / 740.6 | 1407.7 / 1608.7 |
| tokens256-tuning | tuning | Apple M2 Pro (16 GB) | yes | 37.4 / 44.3 | 3.8 / 4.2 | 845.2 / 1099.0 | 0.0 / 0.1 | 443.0 / 461.0 | 1336.9 / 1606.3 |
| tokens384-normalized-tuning | tuning | Apple M2 Pro (16 GB) | yes | 37.3 / 42.9 | 3.4 / 3.9 | 690.1 / 859.9 | 0.0 / 0.0 | 720.6 / 747.5 | 1455.9 / 1644.5 |
| baseline-heldout | heldout | Apple M2 Pro (16 GB) | yes | 34.3 / 43.3 | 3.1 / 3.4 | 266.7 / 362.1 | 0.0 / 0.0 | 960.3 / 966.7 | 1271.5 / 1361.3 |
| final-heldout | heldout | Apple M2 Pro (16 GB) | yes | 35.1 / 40.9 | 3.5 / 4.0 | 721.7 / 948.4 | 0.0 / 0.0 | 725.7 / 754.6 | 1493.2 / 1745.2 |
| first-build/baseline-tuning | tuning | Apple M2 Pro (16 GB) | no | 43.0 / 51.0 | 5.1 / 6.8 | 4377.4 / 4470.2 | 0.0 / 0.1 | 960.6 / 976.8 | 5389.8 / 5485.6 |
| first-build/baseline-cached-tuning | tuning | Apple M2 Pro (16 GB) | yes | 37.8 / 46.0 | 4.0 / 5.9 | 279.3 / 359.4 | 0.0 / 0.0 | 960.7 / 969.8 | 1292.8 / 1358.7 |

## Held-Out Answers, Judge Grades, and Human Agreement

Equivalent paid-API rates (USD per 1M tokens, read on 2026-12-28, status: configured):

- **embedding:** `text-embedding-3-small`, input=$0.0200/1M (https://developers.openai.com/api/docs/models/text-embedding-3-small)
- **answer:** `gpt-4o-mini` (deprecated), input=$0.1500/1M, output=$0.6000/1M (https://developers.openai.com/api/docs/models/gpt-4o-mini)
- **judge:** `openai/gpt-oss-120b on Groq`, input=$0.3300/1M, output=$0.7100/1M (https://console.groq.com/docs/model/openai/gpt-oss-120b)

These runs cost $0. Equivalent paid costs are an estimate from our token counts, which come from another model's tokenizer. An embedding cost is shown only if a summary file records embedding tokens.

Each answer run's provenance commit is shown in the table below; `baseline-answers.json` and the tuning answers come from the commits recorded in their own provenance rather than sharing a commit with every search run. The `normalized`-only setup (`chars-4000`, `normalized`) was never answered on held-out questions. Answer summary files do not record declined counts.

### Held-Out Answers

| Run | Config | Passages | Questions | Prompt Tokens (Total / Mean) | Time P50 / Mean / Total (s) | Citations (With / Valid / Invalid / Expected Rate) | Commit | Equivalent Cost |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Baseline (5p) (`baseline-answers`) | chars-4000, whitespace | 5 | 100 | 410073 / 4100.7 | 27.7 / 28.4 / 2840.7 | 85 / 160 / 0 / 0.694 | `7a5c7412` | $0.1143 |
| Final 5p (`first-build/final-answers`) | tokens-384, normalized | 5 | 100 | 192724 / 1927.2 | 21.8 / 23.2 / 2320.8 | 79 / 167 / 0 / 0.754 | `7a5c7412` | $0.0781 |
| Final 12p (`final-answers`) | tokens-384, normalized | 12 | 100 | 440470 / 4404.7 | 31.2 / 32.5 / 3251.4 | 87 / 265 / 0 / 0.623 | `c40d686e` | $0.1266 |

### Tuning Answers

| Run | Config | Passages | Questions | Prompt Tokens (Total / Mean) | Time P50 / Mean / Total (s) | Citations (With / Valid / Invalid / Expected Rate) | Commit | Equivalent Cost |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Baseline tuning (5p) (`baseline-tuning-answers`) | chars-4000, whitespace | 5 | 100 | 419286 / 4192.9 | 27.4 / 30.7 / 3074.7 | 87 / 168 / 0 / 0.673 | `c40d686e` | $0.1202 |
| Normalized tuning (5p) (`normalized-tuning-answers`) | chars-4000, normalized | 5 | 100 | 419754 / 4197.5 | 28.1 / 30.5 / 3050.9 | 90 / 172 / 0 / 0.674 | `c40d686e` | $0.1198 |
| Tokens-384 + normalized tuning (12p) (`tokens384-normalized-p12-tuning-answers`) | tokens-384, normalized | 12 | 100 | 441235 / 4412.4 | 33.1 / 33.7 / 3374.6 | 92 / 305 / 0 / 0.656 | `c40d686e` | $0.1295 |

### Blinded Judge Grades (judge: `openai/gpt-oss-120b`)

| Variant | Graded | Correct | Completeness | Correct Refusals | Wrong Refusals | Failed Grades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 99/100 | 0.545 | 0.652 | 0.900 | 0.101 | 1 |
| final | 100/100 | 0.500 | 0.624 | 1.000 | 0.100 | 0 |

Paired grade differences (99 questions, 95% bootstrap CI):

| Metric | Direction | Difference | 95% CI | Interpretation |
| --- | --- | ---: | --- | --- |
| correct | higher is better | -0.0404 | [-0.1212, +0.0404] | no clear change |
| completeness | higher is better | -0.0248 | [-0.0772, +0.0259] | no clear change |
| wrong_refusal | lower is better | +0.0000 | [-0.0562, +0.0562] | no clear improvement |

### Human Agreement

Sampled labels: 50 (judge: `openai/gpt-oss-120b`).

| Dimension | Agreement Rate | Cohen's Kappa |
| --- | ---: | ---: |
| Correct | 0.960 | 0.919 |
| Declined | 1.000 | 1.000 |
