-- Finished answers and searches, kept until anything in their library changes.
ALTER TABLE libraries ADD COLUMN revision BIGINT NOT NULL DEFAULT 0;

CREATE TABLE response_cache (
    library_id UUID NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
    key BYTEA NOT NULL,
    -- Everything but the question: entries that share it may answer a similar question.
    context_key BYTEA NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('answer', 'search')),
    question TEXT NOT NULL,
    vector BYTEA,
    payload JSONB NOT NULL,
    hits INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (library_id, key)
);

CREATE INDEX response_cache_context_idx
    ON response_cache (library_id, context_key, created_at DESC);
CREATE INDEX response_cache_expires_idx
    ON response_cache (expires_at);

-- A trigger, so that no present or future way of changing a document can leave an old answer,
-- or a deleted document's text, behind.
CREATE FUNCTION forget_cached_responses() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE libraries SET revision = revision + 1 WHERE id = NEW.library_id;
    DELETE FROM response_cache WHERE library_id = NEW.library_id;
    RETURN NULL;
END;
$$;

CREATE TRIGGER documents_forget_cached_responses
    AFTER UPDATE ON documents
    FOR EACH ROW
    WHEN (
        (OLD.published_version_id, OLD.deleted_at, OLD.source_url, OLD.metadata, OLD.access)
        IS DISTINCT FROM
        (NEW.published_version_id, NEW.deleted_at, NEW.source_url, NEW.metadata, NEW.access)
    )
    EXECUTE FUNCTION forget_cached_responses();
