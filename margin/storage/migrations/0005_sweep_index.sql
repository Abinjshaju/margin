CREATE INDEX versions_sweep_idx
    ON versions (state, superseded_at)
    WHERE state IN ('failed', 'superseded');
