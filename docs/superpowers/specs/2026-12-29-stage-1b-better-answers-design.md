# Stage 1b: better answers

Status: approved direction, selection rules fixed before any trial result · 2026-12-29

## Why

Stage 1 improved search but not answers: 54.5% of held-out answers were correct with the original settings, and that setup stayed the default. A better answer rate matters more than any new feature.

## What we know from the tuning questions

For 88 of the 100 answered tuning questions the dataset names the documents that hold the answer.

| Finding | Number |
|---|---|
| Every needed document is in the five passages sent | 55 of 88 |
| Every needed document is in the top 12 / top 25 passages | 65 / 68 of 88 |
| Same, for project questions, which need 4.8 documents on average | 1 of 13 in the top five, 7 of 13 in the top 12 |
| "Semantic" questions, worded unlike the document, found in the top 25 | 6 of 13 |
| Median document length | about 4,300 characters, or two passages |

So there are three separate problems: too few documents reach the model, some documents are never found, and some answers fail even with the right documents.

## Changes to test

1. **Whole documents.** Send the full text of each matching document, within a token budget, not only the matching passage.
2. **Search in steps.** Ask the model for two to four short searches, run each, then merge the results.
3. **Stronger answering model.** Tried only if a limit test shows the current model is the bottleneck. The limit test gives the current model exactly the right documents, so it shows the best any search change could reach.

## Design

The benchmark's documents are short and have one page. Real PDFs are longer, so "whole document" becomes "the text around each match":

1. Take the matching passages in rank order. Skip one that an earlier match already brought in.
2. Around each match, add neighbouring passages of the same document, nearest first, up to 3,500 tokens. A short document is therefore sent whole.
3. Stop after eight matches, or when the prompt would pass 12,500 tokens.
4. Each page of the added text becomes its own numbered source, so every citation still opens one exact page. Text repeated between neighbouring passages appears once.

Search in steps: the chat model writes two to four short searches. The original question always runs too and counts double. Results merge by rank (`weight / (10 + rank)`). Any planning failure leaves only the original question.

## Rules

Fixed before the trials ran:

- Trials use only the 188 scorable tuning questions, and the same 100 tuning questions for answers.
- Trials may use throwaway scripts. Nothing enters the app until its trial wins, and then it is built with tests and reviewed.
- A change is kept if it gets at least 5 more of the 100 tuning answers correct than the setup it builds on. A smaller gain is dropped, because it could easily be chance and adds code to maintain.
- Added waiting time is reported beside every gain.
- The winner is compared **once** with the original on 100 held-out questions that no answer run has used. Both setups run again on those questions, because their mix of question types differs from Stage 1 and the 54.5% can't be reused.
- The public judge is the same as in Stage 1. The result is published whether or not it improved.
- Everything costs $0.

## What must not change

- Citation numbers match between the text and the returned sources, and a citation opens the right page.
- Pages stay 1-indexed, and a question about one document only reads that document.
- If the extra model step fails, Margin falls back to today's single search and still answers.

## Acceptance

- [x] Each change has its own measured effect on the tuning questions, including any that didn't help. *(Measured with a private judge, so these scores are not published.)*
- [x] The chosen setup and the original are compared once on unused held-out questions.
- [x] The report and README give the result, its uncertainty and the added waiting time.
- [x] Uploading, asking, citations and highlights still work in the browser.
- [x] Tests, type checks and a fresh-copy install pass.
