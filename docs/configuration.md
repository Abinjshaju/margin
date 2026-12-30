# Operations & CLI Commands

## Index Rebuild and Check

Margin stores every passage's embedding vector in Postgres (`passage_vectors`), so index settings other than the embedding model or vector size can be rebuilt without re-embedding:

```bash
margin index rebuild
margin index check
```

- **`margin index rebuild`**:
  - Acquires an exclusive session advisory lock so only one rebuild runs at a time.
  - Refuses with an error if the configured `embedding_model` or `vector_size` differs from the stored vectors (re-import is required for a new embedding model).
  - Creates (or resumes) a `building` Qdrant collection, copies every published, non-deleted document version in 128-passage batches under `FOR SHARE`, verifies and repairs any concurrent changes, switches the Qdrant alias and collection states atomically, runs one smoke search through the alias, and deletes the retired collection.
  - Active searches continue uninterrupted against the old collection until the alias switches.
- **`margin index check`**:
  - Compares published, non-deleted documents in Postgres against the active Qdrant collection without modifying either store.
  - Exits with `1` and prints up to 20 differing `version_id`s if any passages are missing or counts disagree.

## Bulk Folder Import

Import all supported files (`.pdf`, `.txt`, `.md`) from a local directory directly into a library:

```bash
margin import LIBRARY FOLDER [--wait]
```

- Walks `FOLDER` in sorted order, using the Unicode-NFC relative path with `/` separators as each document's `source_id`.
- Skips hidden files and directories, symlinks pointing outside `FOLDER`, empty files, files over 25 MB, unsupported types, and paths over 500 characters.
- Re-running on the same folder leaves unchanged files untouched (`created=False`) and uploads only new or modified files.
- Waits with exponential backoff (2 s to 30 s) on queue `Overloaded` or transient database outages; stops cleanly on `StorageFull` or `Ctrl+C` (finishing the current file).
- Pass `--wait` to follow the run's background jobs until each reaches `ready` or `failed` (exits with `1` if any fail).
