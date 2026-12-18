-- Complete PostgreSQL schema for Autonomous Email-to-Answer Intelligence Subsystem
-- Idempotent so it can be applied safely on both fresh and existing databases.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Hard embedding space lock (single-row table)
CREATE TABLE IF NOT EXISTS index_metadata (
    id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    embedding_model TEXT NOT NULL,
    embedding_dim INT NOT NULL CHECK (embedding_dim > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Email conversation threads (Email -> Thread relationship)
CREATE TABLE IF NOT EXISTS threads (
    thread_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_key TEXT UNIQUE NOT NULL,
    subject TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_threads_created_at ON threads (created_at DESC);

-- 3. Ingested PDF attachment sources (Email -> Attachment -> PDF relationship)
CREATE TABLE IF NOT EXISTS sources (
    source_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    attached_by_message_id UUID NULL,
    attached_by_rfc_message_id TEXT,
    email_filename TEXT NOT NULL,
    subject TEXT,
    attachment_filename TEXT NOT NULL,
    raw_bytes_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size BIGINT NOT NULL CHECK (byte_size >= 0),
    physical_page_count INT NOT NULL DEFAULT 0 CHECK (physical_page_count >= 0),
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE sources ADD COLUMN IF NOT EXISTS thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS attached_by_message_id UUID NULL;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS attached_by_rfc_message_id TEXT;

CREATE INDEX IF NOT EXISTS idx_sources_sha256 ON sources (sha256);
CREATE INDEX IF NOT EXISTS idx_sources_thread_id ON sources (thread_id);
CREATE INDEX IF NOT EXISTS idx_sources_created_at ON sources (created_at DESC);

-- 4. ClamAV malware scan audit receipts (fail-closed gate before PyMuPDF)
CREATE TABLE IF NOT EXISTS scan_receipts (
    receipt_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    engine_version TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('CLEAN', 'INFECTED', 'ERROR')),
    signature TEXT,
    quarantine_path TEXT,
    scanned_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_scan_receipts_source_id ON scan_receipts (source_id);

-- 5. Chronologically split email thread messages (UTC-normalized)
CREATE TABLE IF NOT EXISTS email_messages (
    message_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    source_id UUID NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    rfc_message_id TEXT,
    in_reply_to TEXT,
    references_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    sender TEXT,
    recipients JSONB NOT NULL DEFAULT '[]'::jsonb,
    subject TEXT,
    sent_at_utc TIMESTAMPTZ,
    sequence_num INT NOT NULL CHECK (sequence_num >= 1),
    body_text TEXT NOT NULL,
    content_hash TEXT,
    parsed_directives_json JSONB
);

ALTER TABLE email_messages ADD COLUMN IF NOT EXISTS thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE;
ALTER TABLE email_messages ADD COLUMN IF NOT EXISTS subject TEXT;
ALTER TABLE email_messages ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE email_messages ALTER COLUMN source_id DROP NOT NULL;
ALTER TABLE email_messages DROP CONSTRAINT IF EXISTS email_messages_source_id_sequence_num_key;

DO $$
BEGIN
    ALTER TABLE sources
        ADD CONSTRAINT fk_sources_attached_by_message
        FOREIGN KEY (attached_by_message_id) REFERENCES email_messages(message_id) ON DELETE SET NULL;
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

CREATE INDEX IF NOT EXISTS idx_email_messages_source_seq ON email_messages (source_id, sequence_num);
CREATE INDEX IF NOT EXISTS idx_email_messages_thread_seq ON email_messages (thread_id, sequence_num);
CREATE INDEX IF NOT EXISTS idx_email_messages_rfc_id ON email_messages (rfc_message_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_email_messages_source_seq_uniq
    ON email_messages (source_id, sequence_num) WHERE source_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_email_messages_thread_seq_uniq
    ON email_messages (thread_id, sequence_num) WHERE thread_id IS NOT NULL;

-- 5. Per-page physical PDF profile and extraction status (pre-committed 1..N)
CREATE TABLE IF NOT EXISTS page_manifest (
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    page_type TEXT NOT NULL CHECK (page_type IN ('digital', 'scanned', 'vector_outlined', 'hybrid')),
    native_text_chars INT NOT NULL DEFAULT 0 CHECK (native_text_chars >= 0),
    vector_drawing_count INT NOT NULL DEFAULT 0 CHECK (vector_drawing_count >= 0),
    embedded_image_area_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (embedded_image_area_ratio >= 0.0 AND embedded_image_area_ratio <= 1.0),
    text_column_count INT NOT NULL DEFAULT 0 CHECK (text_column_count >= 0),
    orientation_angle INT NOT NULL DEFAULT 0 CHECK (orientation_angle IN (0, 90, 180, 270)),
    mixed_native_image BOOLEAN NOT NULL DEFAULT FALSE,
    has_table_signals BOOLEAN NOT NULL DEFAULT FALSE,
    canonical_objects_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    selected_tool TEXT,
    escalated_to_vlm BOOLEAN NOT NULL DEFAULT FALSE,
    ink_coverage_ratio DOUBLE PRECISION,
    extracted_bbox_coverage DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'partially_completed', 'escalated', 'failed', 'needs_review')),
    PRIMARY KEY (source_id, physical_page_num)
);

ALTER TABLE page_manifest ADD COLUMN IF NOT EXISTS canonical_objects_json JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE page_manifest ADD COLUMN IF NOT EXISTS has_table_signals BOOLEAN NOT NULL DEFAULT FALSE;

-- 6. Extracted granular document units
CREATE TABLE IF NOT EXISTS extracted_units (
    unit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    unit_type TEXT NOT NULL CHECK (unit_type IN ('text', 'heading', 'footnote', 'figure', 'chart')),
    heading_path TEXT,
    content_text TEXT NOT NULL,
    structured_json JSONB,
    bbox_json JSONB,
    confidence DOUBLE PRECISION,
    extractor TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_extracted_units_source_page ON extracted_units (source_id, physical_page_num);

-- 7. Full atomic tables
CREATE TABLE IF NOT EXISTS structured_tables (
    table_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    table_title TEXT,
    flattened_headers JSONB NOT NULL DEFAULT '[]'::jsonb,
    rows_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    markdown_text TEXT NOT NULL,
    detected_unit TEXT,
    footnote_unit_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    row_count INT NOT NULL DEFAULT 0,
    col_count INT NOT NULL DEFAULT 0,
    integrity_status TEXT NOT NULL DEFAULT 'valid'
);

CREATE INDEX IF NOT EXISTS idx_structured_tables_source_page ON structured_tables (source_id, physical_page_num);

-- 8. Token-safe searchable chunks (<= 420 tokens for BAAI/bge-base-en-v1.5)
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    source_id UUID NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT CHECK (physical_page_num IS NULL OR physical_page_num >= 1),
    chunk_type TEXT NOT NULL CHECK (chunk_type IN ('prose', 'table_row_group', 'figure', 'email_message')),
    parent_table_id UUID NULL REFERENCES structured_tables(table_id) ON DELETE SET NULL,
    token_count INT NOT NULL CHECK (token_count >= 0 AND token_count <= 420),
    content_text TEXT NOT NULL,
    tsv TSVECTOR,
    embedding VECTOR(768),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE;
ALTER TABLE chunks ALTER COLUMN source_id DROP NOT NULL;

CREATE INDEX IF NOT EXISTS idx_chunks_source_id ON chunks (source_id);
CREATE INDEX IF NOT EXISTS idx_chunks_thread_id ON chunks (thread_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_table_id ON chunks (parent_table_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_trgm ON chunks USING GIN (content_text gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- 9. Verified Q&A answers
CREATE TABLE IF NOT EXISTS answers (
    answer_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    source_id UUID NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    question_text TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('email_extracted', 'ad_hoc')),
    status TEXT NOT NULL CHECK (status IN ('VERIFIED', 'UNSUPPORTED')),
    answer_text TEXT NOT NULL,
    reported_values_json JSONB,
    calculation_plan_json JSONB,
    calculated_result_json JSONB,
    cited_chunk_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    verifier_checks_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE answers ADD COLUMN IF NOT EXISTS thread_id UUID NULL REFERENCES threads(thread_id) ON DELETE CASCADE;
ALTER TABLE answers ALTER COLUMN source_id DROP NOT NULL;

CREATE INDEX IF NOT EXISTS idx_answers_source_id ON answers (source_id);
CREATE INDEX IF NOT EXISTS idx_answers_thread_id ON answers (thread_id);

-- 10. AI call & stage telemetry
CREATE TABLE IF NOT EXISTS ai_call_logs (
    log_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NULL REFERENCES sources(source_id) ON DELETE SET NULL,
    stage TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    call_count INT NOT NULL DEFAULT 1,
    input_tokens INT NOT NULL DEFAULT 0,
    output_tokens INT NOT NULL DEFAULT 0,
    latency_ms INT NOT NULL DEFAULT 0,
    estimated_cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_call_logs_source_id ON ai_call_logs (source_id);
CREATE INDEX IF NOT EXISTS idx_ai_call_logs_stage ON ai_call_logs (stage);

-- 11. Migration tracking, durable processing jobs & per-page checkpoints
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

-- 12. Epic 2: Immutable extraction run versioning, validation findings, and table bboxes
CREATE TABLE IF NOT EXISTS extraction_runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    version_num INT NOT NULL CHECK (version_num >= 1),
    job_id UUID NULL REFERENCES processing_jobs(job_id) ON DELETE SET NULL,
    selected_tool TEXT NOT NULL,
    extractor_version TEXT,
    escalated_to_vlm BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL CHECK (
        status IN ('completed', 'partially_completed', 'escalated', 'failed', 'needs_review')
    ),
    ink_coverage_ratio DOUBLE PRECISION,
    extracted_bbox_coverage DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    completeness_passed BOOLEAN NOT NULL DEFAULT TRUE,
    issues_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_current BOOLEAN NOT NULL DEFAULT FALSE,
    superseded_by_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE SET NULL,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source_id, physical_page_num, version_num)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_extraction_runs_current_uniq
    ON extraction_runs (source_id, physical_page_num)
    WHERE is_current = TRUE;

CREATE INDEX IF NOT EXISTS idx_extraction_runs_source_page
    ON extraction_runs (source_id, physical_page_num, version_num DESC);

CREATE TABLE IF NOT EXISTS validation_findings (
    finding_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    finding_code TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'warning' CHECK (severity IN ('info', 'warning', 'error')),
    message TEXT,
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    resolved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_validation_findings_run
    ON validation_findings (run_id);

CREATE INDEX IF NOT EXISTS idx_validation_findings_source_page
    ON validation_findings (source_id, physical_page_num);

ALTER TABLE page_manifest
    ADD COLUMN IF NOT EXISTS current_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE SET NULL;

ALTER TABLE extracted_units
    ADD COLUMN IF NOT EXISTS extraction_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS idx_extracted_units_run_id ON extracted_units (extraction_run_id);

ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS extraction_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE CASCADE;
ALTER TABLE structured_tables ADD COLUMN IF NOT EXISTS bbox_json JSONB;
ALTER TABLE structured_tables ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION;
ALTER TABLE structured_tables ADD COLUMN IF NOT EXISTS extractor TEXT;
CREATE INDEX IF NOT EXISTS idx_structured_tables_run_id ON structured_tables (extraction_run_id);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS extraction_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_chunks_run_id ON chunks (extraction_run_id);

-- 13. Epic 3: Cross-page logical tables & ordered table segments
CREATE TABLE IF NOT EXISTS logical_tables (
    logical_table_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    canonical_title TEXT,
    heading_path TEXT,
    detected_unit TEXT,
    col_count INT NOT NULL DEFAULT 0,
    flattened_headers JSONB NOT NULL DEFAULT '[]'::jsonb,
    start_page_num INT NOT NULL CHECK (start_page_num >= 1),
    end_page_num INT NOT NULL CHECK (end_page_num >= 1),
    segment_count INT NOT NULL DEFAULT 1 CHECK (segment_count >= 1),
    total_rows INT NOT NULL DEFAULT 0,
    stitch_confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    stitch_status TEXT NOT NULL DEFAULT 'auto_linked' CHECK (
        stitch_status IN ('auto_linked', 'needs_review', 'verified', 'rejected')
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_logical_tables_source_pages
    ON logical_tables (source_id, start_page_num, end_page_num);

CREATE INDEX IF NOT EXISTS idx_logical_tables_status
    ON logical_tables (source_id, stitch_status);

CREATE TABLE IF NOT EXISTS table_segments (
    segment_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    logical_table_id UUID NOT NULL REFERENCES logical_tables(logical_table_id) ON DELETE CASCADE,
    table_id UUID NOT NULL UNIQUE REFERENCES structured_tables(table_id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    physical_page_num INT NOT NULL CHECK (physical_page_num >= 1),
    segment_order INT NOT NULL CHECK (segment_order >= 1),
    match_confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    match_reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    inherited_heading_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (logical_table_id, segment_order)
);

CREATE INDEX IF NOT EXISTS idx_table_segments_logical_order
    ON table_segments (logical_table_id, segment_order);

CREATE INDEX IF NOT EXISTS idx_table_segments_source_page
    ON table_segments (source_id, physical_page_num);

ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS logical_table_id UUID NULL REFERENCES logical_tables(logical_table_id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_structured_tables_logical_id ON structured_tables (logical_table_id);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS logical_table_id UUID NULL REFERENCES logical_tables(logical_table_id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_chunks_logical_table_id ON chunks (logical_table_id);

-- 14. Epic 6: Tenant-ready scoping and security audit logs
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id UUID PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO tenants (tenant_id, slug, display_name, status)
VALUES ('00000000-0000-0000-0000-000000000001', 'default', 'Default Tenant', 'active')
ON CONFLICT (tenant_id) DO NOTHING;

ALTER TABLE threads
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_threads_tenant_created ON threads (tenant_id, created_at DESC);

ALTER TABLE sources
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_sources_tenant_created ON sources (tenant_id, created_at DESC);

ALTER TABLE processing_jobs
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_processing_jobs_tenant_created ON processing_jobs (tenant_id, created_at DESC);

ALTER TABLE logical_tables
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_logical_tables_tenant ON logical_tables (tenant_id, source_id);

ALTER TABLE answers
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_answers_tenant ON answers (tenant_id, thread_id);

ALTER TABLE ai_call_logs
    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
    REFERENCES tenants(tenant_id);
CREATE INDEX IF NOT EXISTS idx_ai_call_logs_tenant ON ai_call_logs (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(tenant_id),
    request_id TEXT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT,
    status_code INT NOT NULL DEFAULT 200,
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created ON audit_logs (tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_request_id ON audit_logs (request_id);

-- 15. Cross-references between sections (Note N / Annex X / Note column) -> target page range
CREATE TABLE IF NOT EXISTS section_references (
    reference_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    from_page INT NOT NULL CHECK (from_page >= 1),
    from_chunk_id UUID NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    from_table_id UUID NULL REFERENCES structured_tables(table_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('note', 'annex')),
    label TEXT NOT NULL,
    row_label TEXT,
    target_start_page INT NOT NULL CHECK (target_start_page >= 1),
    target_end_page INT NOT NULL CHECK (target_end_page >= target_start_page),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (from_chunk_id IS NOT NULL OR from_table_id IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_section_references_chunk ON section_references (from_chunk_id);
CREATE INDEX IF NOT EXISTS idx_section_references_table ON section_references (from_table_id);
CREATE INDEX IF NOT EXISTS idx_section_references_source ON section_references (source_id);
