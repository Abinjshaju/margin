CREATE INDEX versions_sha256_idx
    ON versions (sha256);

CREATE INDEX jobs_version_import_idx
    ON jobs (version_id, created_at DESC, id DESC)
    WHERE kind = 'import';
