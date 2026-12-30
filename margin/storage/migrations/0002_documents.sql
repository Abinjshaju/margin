CREATE TABLE documents (
    id UUID PRIMARY KEY,
    library_id UUID NOT NULL REFERENCES libraries(id),
    source_id TEXT,
    source_url TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    access TEXT[] NOT NULL DEFAULT '{library}' CHECK (cardinality(access) > 0),
    newest_number INT NOT NULL DEFAULT 0,
    published_version_id UUID,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX documents_library_source_id_uidx
    ON documents (library_id, source_id)
    WHERE source_id IS NOT NULL AND deleted_at IS NULL;

CREATE INDEX documents_library_list_idx
    ON documents (library_id, created_at DESC, id DESC)
    WHERE deleted_at IS NULL;

CREATE TABLE versions (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    number INT NOT NULL,
    filename TEXT NOT NULL,
    media_type TEXT NOT NULL,
    sha256 BYTEA NOT NULL,
    size_bytes BIGINT NOT NULL,
    page_count INT,
    passage_count INT NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK (state IN ('importing', 'ready', 'failed', 'superseded')),
    superseded_at TIMESTAMPTZ,
    index_purged BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, number)
);

-- An index rebuild asks what changed since a time, and which versions are still importing.
CREATE INDEX documents_published_version_idx
    ON documents (published_version_id)
    WHERE published_version_id IS NOT NULL;

CREATE INDEX documents_deleted_at_idx
    ON documents (deleted_at)
    WHERE deleted_at IS NOT NULL;

CREATE INDEX versions_created_at_idx
    ON versions (created_at);

CREATE INDEX versions_superseded_at_idx
    ON versions (superseded_at)
    WHERE superseded_at IS NOT NULL;

CREATE INDEX versions_importing_idx
    ON versions (id)
    WHERE state = 'importing';

CREATE TABLE passages (
    version_id UUID NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    position INT NOT NULL,
    page INT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (version_id, position)
);

CREATE TABLE passage_vectors (
    version_id UUID NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    position INT NOT NULL,
    vector BYTEA NOT NULL,
    PRIMARY KEY (version_id, position)
);

ALTER TABLE passage_vectors ALTER COLUMN vector SET STORAGE EXTERNAL;

CREATE TABLE jobs (
    id UUID PRIMARY KEY,
    library_id UUID NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('import', 'delete')),
    document_id UUID,
    version_id UUID,
    state TEXT NOT NULL CHECK (state IN ('queued', 'processing', 'ready', 'failed')),
    phase TEXT,
    done INT NOT NULL DEFAULT 0,
    total INT NOT NULL DEFAULT 0,
    attempts INT NOT NULL DEFAULT 0,
    claim INT NOT NULL DEFAULT 0,
    lease_until TIMESTAMPTZ,
    run_after TIMESTAMPTZ NOT NULL DEFAULT now(),
    reason_code TEXT,
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);

CREATE INDEX jobs_claimable_idx
    ON jobs ((kind = 'delete') DESC, created_at ASC, id ASC)
    WHERE state IN ('queued', 'processing');

CREATE INDEX jobs_version_idx
    ON jobs (version_id, created_at DESC, id DESC);

CREATE INDEX jobs_finished_at_idx
    ON jobs (finished_at)
    WHERE finished_at IS NOT NULL;

CREATE TABLE idempotency_keys (
    library_id UUID NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    request_sha256 BYTEA NOT NULL,
    document_id UUID NOT NULL,
    job_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (library_id, key)
);

CREATE TABLE index_collections (
    name TEXT PRIMARY KEY,
    state TEXT NOT NULL CHECK (state IN ('building', 'active', 'retired')),
    profile JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
