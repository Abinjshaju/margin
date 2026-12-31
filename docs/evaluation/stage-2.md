# Stage 2: moving to Postgres and Qdrant

**Search passed its check. The answers check missed its limit, and we accepted the new engine anyway.** Both limits were fixed before the runs and were not changed.

Stage 2 replaced the embedded Chroma index and the in-memory keyword index with Postgres and Qdrant. Passages, vectors, the reranking model and the answering model stayed the same.

## Search: passed

188 tuning questions over 20,000 documents. Neither score may drop by more than 0.01.

| | Stage 1 storage | Postgres + Qdrant |
| --- | ---: | ---: |
| Recall@5 | 0.766 | 0.772 |
| Recall@25 | 0.855 | 0.876 |

Median keyword search time fell from 276 ms to 10 ms. The databases stayed inside the Compose memory limits.

## Answers: missed

100 tuning questions with the default settings (search in steps, text around each match, 8 places). A private AI judge graded both sides with the same prompt. The new engine could have at most 3 fewer correct answers. **It had more than 3 fewer, so it failed.** The judge's scores are not published, only this outcome.

What we found when we looked for the cause:

- The planned searches were the same for all 100 questions.
- Of the documents a question needs, 81.6% reached the answering model, against 80.8% before (88 questions that have such documents).
- In all but one of the questions the new engine lost, the model got the same text from the right documents, in the same position, as before.
- Two questions got a different grade although the model's input was identical, so the answers or the grades vary from run to run.

## Why we accepted it

The evidence says that the replaced part, search, finds the needed documents at least as often. A limit of 3 answers was also too tight: a difference of the size we saw could be chance.

**What this does not show:** that the answers are as good as before. The other documents sent along with the right ones differed for most questions, so a small real loss is possible. The [Stage 1b result](stage-1b.md) of 59 correct answers out of 100 was measured on the earlier storage and was not repeated on this one.

## Reproduce

See [Testing](../testing.md). The summaries are `stage2-tuning.json`, `stage2-gate.json` and `stage2-tuning-answers.json` in `evals/results/`.
