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
    selected_tool TEXT,
    escalated_to_vlm BOOLEAN NOT NULL DEFAULT FALSE,
    ink_coverage_ratio DOUBLE PRECISION,
    extracted_bbox_coverage DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'partially_completed', 'escalated', 'failed', 'needs_review')),
    PRIMARY KEY (source_id, physical_page_num)
);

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
