# Stage 1b Answer Quality Evaluation

> **Caveat:** These results use 100 held-out questions from a 20,000-document sample of EnterpriseRAG-Bench. The question-type mix differs from Stage 1, so these scores are not comparable with Stage 1's 54.5% or the 500,000-document leaderboard.

## What Changed

- **`stage1b-before` (original pipeline):** `chars-4000`, `whitespace`, 5 passages, single-step search, raw matching passages.
- **`stage1b-after` (current default):** `chars-4000`, `whitespace`, 8 matching places, search in steps, and surrounding text around each match within the 12,500-token prompt budget.

## Result

On held-out answer correctness, `stage1b-after` is clearly better than `stage1b-before` (paired difference +0.1000, 95% CI [+0.0100, +0.1800]).

| Metric | `stage1b-before` | `stage1b-after` | Paired Difference (95% CI) |
| --- | ---: | ---: | --- |
| Graded | 100/100 | 100/100 | 100 paired |
| Correct answers | 0.490 | 0.590 | +0.1000 [+0.0100, +0.1800] (clearly better) |
| Completeness | 0.566 | 0.670 | +0.1041 [+0.0476, +0.1632] (clear improvement) |
| Declined (refusals) | correct=2 (1.000), wrong=17 (0.173) | correct=1 (0.500), wrong=9 (0.092) | wrong_refusal -0.0816 [-0.1429, -0.0204] (clear improvement) |
| Median / P95 answer time | 27.5s / 44.6s | 43.1s / 70.1s | answer generation only, not search or planning |
| Invalid citations | 1 | 0 | - |
| Failed plans | n/a | 0 | - |
| Failed grades | 0 | 0 | - |

### Blinded Judge Grades (judge: `openai/gpt-oss-120b`)

| Variant | Graded | Correct | Completeness | Correct Refusals | Wrong Refusals | Failed Grades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stage1b-after | 100/100 | 0.590 | 0.670 | 0.500 | 0.092 | 0 |
| stage1b-before | 100/100 | 0.490 | 0.566 | 1.000 | 0.173 | 0 |

Paired grade differences (100 questions, 95% bootstrap CI):

| Metric | Direction | Difference | 95% CI | Interpretation |
| --- | --- | ---: | --- | --- |
| correct | higher is better | +0.1000 | [+0.0100, +0.1800] | clear improvement |
| completeness | higher is better | +0.1041 | [+0.0476, +0.1632] | clear improvement |
| wrong_refusal | lower is better | -0.0816 | [-0.1429, -0.0204] | clear improvement |

## Results by Question Type

Small question-type groups show nothing alone and have wide uncertainty.

| Type | Questions | Graded (Before / After) | Correct (Before / After) | Completeness (Before / After) |
| --- | ---: | --- | --- | --- |
| basic | 30 | 30 / 30 | 0.633 / 0.767 | 0.689 / 0.811 |
| completeness | 1 | 1 / 1 | 0.000 / 0.000 | 0.125 / 0.350 |
| conflicting_info | 1 | 1 / 1 | 0.000 / 0.000 | 0.000 / 0.800 |
| constrained | 7 | 7 / 7 | 0.429 / 0.286 | 0.803 / 0.894 |
| info_not_found | 2 | 2 / 2 | 1.000 / 1.000 | 1.000 / 1.000 |
| intra_document_reasoning | 14 | 14 / 14 | 0.429 / 0.857 | 0.637 / 0.875 |
| miscellaneous | 2 | 2 / 2 | 1.000 / 1.000 | 0.900 / 0.900 |
| project_related | 14 | 14 / 14 | 0.214 / 0.357 | 0.361 / 0.478 |
| semantic | 29 | 29 / 29 | 0.483 / 0.448 | 0.428 / 0.432 |

## Method and Limits

- **Tuning selection:** Setups were chosen on 100 separate tuning questions with a private judge whose scores are not published.
- **Changes considered:** Three changes were considered (text around matches, search in steps, and a stronger answering model). The stronger answering model was not tested because the test machine lacks the memory.
- **Held-out set:** The 100 unused held-out questions were used once.
- **Post-final private check:** After both runs were final, the private judge also graded these answers; that changed no decision and its scores are not published.
- **Type mix:** Because earlier Stage 1 runs already used the first 100 held-out questions, the question-type mix here differs from Stage 1 and is not comparable with Stage 1's 54.5%.
- **Same local model:** Both runs used the same local answering model (`margin-gemma4`).
- **Corpus sample:** Evaluation used a 20,000-document sample from EnterpriseRAG-Bench.
- **Public AI judge:** Graded by one public AI judge (`openai/gpt-oss-120b`), whose Stage 1 agreement with a person was 48 of 50 (that check was on Stage 1 answers, not these Stage 1b answers).
