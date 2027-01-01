# Design decisions

What was chosen, what was rejected, and what each choice costs. [Architecture](architecture.md) describes how the parts work today.

## One install, separate libraries

Several projects can share one Margin. Each gets its own library and keys, and the library always comes from the key, never from the request.

- **Instead of:** a copy of Margin inside every project, which means updating and watching each one.
- **How it is kept safe:** in code, a search needs a scope object, so one without a library can't be written by accident. Postgres checks the library again when it loads the text. Another library's document returns 404, as if it didn't exist.
- **Cost:** one install is a single point of failure for every project that uses it.

## Postgres for the truth, Qdrant for search

Postgres holds documents, passages, vectors and jobs. Qdrant holds an index that can always be rebuilt from it.

| Option | Why not |
| --- | --- |
| Postgres with pgvector only | Simplest to run, but weaker keyword search and harder to grow past ten million passages |
| Postgres with OpenSearch | Excellent keyword search, but heavy for a small install |
| Chroma, used before | Embedded in one process, with the keyword index held in memory |

- **Why vectors are stored twice:** a rebuild then needs no new embedding calls, which are the slowest part of an import.
- **Cost:** two stores have to agree. `margin index check` compares them.

## The job queue is a Postgres table

Workers take jobs with `FOR UPDATE SKIP LOCKED` and hold them with a lease that they keep renewing. If a worker dies, its lease runs out and another continues.

- **Instead of:** RabbitMQ or Redis. A document and its job are now saved in one transaction, so neither can exist without the other.
- **Cost:** it won't match a dedicated queue at high volume. Embedding speed is the limit long before that.

## Search in steps, with surrounding text

Margin plans a few extra searches and sends the model the text around each match. Most wrong answers had come from missing part of the evidence.

- **Evidence:** 59 instead of 49 correct answers out of 100 ([report](evaluation/stage-1b.md)).
- **Cost:** one more model call, and a median of 43 s instead of 28 s to write an answer with a local model.

## Long passages stayed the default

Shorter passages and better keyword splitting found more of the right documents, but the answers did not improve, so the original settings stayed ([report](evaluation/stage-1.md)). Better search scores alone were not enough to change a default.

## Accepting a missed limit

Before the storage move, two limits were fixed: search scores could drop by at most 0.01, and at most 3 fewer of 100 answers could be correct. Search passed. The answers check did not.

The documents that questions needed still reached the model as often as before, so the move was accepted and the miss was published ([report](evaluation/stage-2.md)). A small loss in answers can't be ruled out.

## pypdfium2 reads the PDFs

It replaced PyMuPDF, whose AGPL or paid licence is a poor fit for an engine placed inside other projects. The replacement had to find every fact that the old reader found in the test files ([report](evaluation/pdf-readers.md)).

- **Cost:** Margin detects tables and joins broken words itself.
- Files are read in a separate process with limits, so a bad PDF can't take the worker down.

## Everything in 2 GB

Docker enforces a memory limit on each of the five services, so Margin fits beside other apps on a small server.

- **Reranking runs four passages at a time.** That used about 450 MB instead of 1.6 GB in a test on a laptop, at the same speed.
- **Full vectors stay on disk,** with compressed ones in memory.
- **Cost:** one import runs at a time.

## Stored answers are forgotten on any change

A finished answer is reused only while its library is exactly as it was. A database trigger deletes a library's stored answers whenever one of its documents is published, changed or deleted.

- **Instead of:** working out which answers a change affects. A new document can change any answer, also one that doesn't cite it.
- **Why Postgres and not Redis:** the change and the forgetting are one transaction, so no old answer survives a crash, and there is no extra service.
- **Cost:** a library that changes all the time gains little.

Answers to reworded questions are not reused by default. With `nomic-embed-text`, questions about "paid leave" and "sick leave" scored 0.93 alike, above several real rewordings. Margin therefore also compares the key words, which is safe but matches little.

## No refusal by search score

Refusing to answer when the best passage scores low sounds safe. In 100 saved benchmark answers, a cut-off at 0.5 would have refused 6 questions, 5 of which had cited a right document, and caught none of the 13 the model declined itself. It was not added.

## Any OpenAI-compatible model

Embeddings and answers each have their own address, key and model, so both can run locally. A key for one provider is never sent to another host.

- **Cost:** one install uses one embedding model. Changing it means importing everything again.
