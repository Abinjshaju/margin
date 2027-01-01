-- Finds documents by metadata values without reading the whole library.
CREATE INDEX documents_metadata_idx
    ON documents USING gin (metadata jsonb_path_ops)
    WHERE deleted_at IS NULL;
