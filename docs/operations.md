# Operations and CLI commands

In the Compose setup, run each command in the API container: `docker compose exec api margin …`. For the disk, memory and server settings, see [Deployment](deployment.md).

## Index rebuild and check

Postgres keeps every passage's embedding (`passage_vectors`), so index settings other than the embedding model or vector size can be changed without embedding again:

```bash
margin index rebuild
margin index check
```

- **`margin index rebuild`**
  - Runs one at a time, and refuses if the configured embedding model or vector size differs from the stored vectors: the documents must be imported again.
  - Deletes collections an earlier, interrupted rebuild left behind.
  - Creates or resumes a `building` collection and copies every published version into it. Imports and deletes carry on, and the rebuild catches up with them before it briefly holds them off to compare the two.
  - Switches the Qdrant alias and then records the new state in Postgres. If the process dies between the two, the next start or rebuild follows the alias.
  - Searches use the old collection until the alias switches. It is deleted after one search through the alias succeeds.
- **`margin index check`**
  - Changes nothing. Prints up to 20 versions that lack searchable passages and up to 20 that have points they should not have, and exits with `1` if there are any.
  - The passage totals it prints can differ while imports and deletes run; they don't affect the exit code.

## Response cache

Finished answers and searches are kept in Postgres and reused for the same question, scope, access groups and settings. Any change to a library's documents forgets all of its stored responses.

```bash
margin cache show LIBRARY
margin cache clear LIBRARY
```

| Setting | Default | Purpose |
| --- | --- | --- |
| `MARGIN_CACHE_TTL_SECONDS` | `86400` | Longest life of a stored response; `0` switches the cache off |
| `MARGIN_CACHE_MAX_ENTRIES` | `1000` | Stored responses per library; the oldest go first |
| `MARGIN_SIMILAR_CACHE_THRESHOLD` | unset | Also reuse answers to reworded questions, from this similarity (0.9 to 1); start at `0.95` |

- Only complete answers are kept: not refusals, answers with impossible citations or a failed or missing check, or anything produced while a model or step was down.
- Reworded questions must also share their key words, names and numbers, so few match. The rule can still be wrong, which is why it is off by default.
- A stored response holds the question, the answer and its quotes. Deleting any document of the library removes them at once.

## When a model is down

| Setting | Default | Purpose |
| --- | --- | --- |
| `MARGIN_MODEL_TIMEOUT_SECONDS` | `180` | Longest wait for a model to answer, retries included; for a streamed answer, until it starts and then between pieces |
| `MARGIN_MODEL_MAX_RETRIES` | `2` | Further tries after a timeout, 429 or 5xx, each after a longer, varied pause |
| `MARGIN_FALLBACK_CHAT_BASE_URL`, `_API_KEY`, `_MODEL` | unset | A second model that answers while the first is unavailable |
| `MARGIN_CHECK_ANSWERS` | `false` | Ask the chat model whether the sources support each answer |

- After three failures in a row a model is left alone for 30 seconds, then tried once more, so requests fail quickly instead of queueing.
- **The fallback model receives the question and the document passages.** Don't point it at a hosted service if the documents must stay on your network.
- Without the embedding model, search goes on by keyword and says so (`keyword_only`).
- The answer check adds a model call per answer: expect local answers to take noticeably longer.

## Bulk folder import

Import every `.pdf`, `.txt` and `.md` file of a local folder into a library:

```bash
margin import LIBRARY FOLDER [--wait]
```

With Compose, mount the folder into a container of its own:

```bash
docker compose run --rm -v /path/to/documents:/import:ro worker margin import LIBRARY /import --wait
```

- Walks `FOLDER` in sorted order. Each document's `source_id` is its relative path with `/` separators, in Unicode NFC form; of two names that differ only in that form, one is skipped.
- Skips hidden files and folders, symlinks to folders or leading outside `FOLDER`, broken or looping symlinks, empty files, files over 25 MB, unsupported types and paths over 500 characters.
- Counts a file or folder that can't be read as failed.
- A second run on the same folder leaves unchanged files alone and uploads only new or changed ones.
- Waits, from 2 to 30 seconds at a time, while the import queue is full or the database is unreachable.
- Stops if storage is full or the data folder can't be written.
- `--wait` follows this run's import jobs until each is `ready` or `failed`.
- Ctrl+C finishes the current file and stops; a second Ctrl+C ends at once.
- Exit code: `0` on success, `1` if anything failed, `130` if interrupted.
