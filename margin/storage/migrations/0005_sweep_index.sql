CREATE INDEX versions_sweep_idx
    ON versions (state, superseded_at)
    WHERE state IN ('failed', 'superseded') AND index_purged = FALSE;

CREATE INDEX idempotency_keys_created_at_idx
    ON idempotency_keys (created_at);
