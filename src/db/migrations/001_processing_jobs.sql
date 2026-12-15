-- Epic 1: Migration tracking, durable PostgreSQL job queue, and per-page checkpoints.
-- Additive and idempotent.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS processing_jobs (
    job_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    idempotency_key TEXT UNIQUE,
    payload_sha256 TEXT NOT NULL,
    workflow_type TEXT NOT NULL DEFAULT 'ingest_eml',
    status TEXT NOT NULL DEFAULT 'QUEUED' CHECK (
        status IN (
            'QUEUED',
            'PROFILING',
            'EXTRACTING',
            'INDEXING',
            'RESOLVING',
            'RETRY_WAIT',
            'CANCEL_REQUESTED',
            'CANCELLED',
            'COMPLETED',
            'FAILED'
        )
    ),
    current_stage TEXT NOT NULL DEFAULT 'queued',
    thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE SET NULL,
    source_id UUID NULL REFERENCES sources(source_id) ON DELETE SET NULL,
    spool_dir TEXT NOT NULL,
    total_pages INT NOT NULL DEFAULT 0 CHECK (total_pages >= 0),
    processed_pages INT NOT NULL DEFAULT 0 CHECK (processed_pages >= 0),
    retry_count INT NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    max_retries INT NOT NULL DEFAULT 3 CHECK (max_retries >= 0),
    next_run_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id TEXT,
    lease_expires_at TIMESTAMPTZ,
    heartbeat_at TIMESTAMPTZ,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    error_code TEXT,
    error_summary TEXT,
    result_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_processing_jobs_claimable
    ON processing_jobs (status, next_run_at, created_at)
    WHERE status IN ('QUEUED', 'RETRY_WAIT');

CREATE INDEX IF NOT EXISTS idx_processing_jobs_lease
    ON processing_jobs (lease_expires_at)
    WHERE status IN ('PROFILING', 'EXTRACTING', 'INDEXING', 'RESOLVING', 'CANCEL_REQUESTED');

CREATE INDEX IF NOT EXISTS idx_processing_jobs_created_at
    ON processing_jobs (created_at DESC);

CREATE TABLE IF NOT EXISTS job_page_checkpoints (
    job_id UUID NOT NULL REFERENCES processing_jobs(job_id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    stage TEXT NOT NULL DEFAULT 'extracted',
    status TEXT NOT NULL CHECK (status IN ('completed', 'escalated', 'partially_completed', 'needs_review', 'failed')),
    selected_tool TEXT,
    error_message TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (job_id, source_id, physical_page_num)
);

CREATE INDEX IF NOT EXISTS idx_job_page_checkpoints_source
    ON job_page_checkpoints (source_id, physical_page_num);
