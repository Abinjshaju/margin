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
