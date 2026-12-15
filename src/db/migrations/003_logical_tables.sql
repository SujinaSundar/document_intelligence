-- Epic 3: Logical cross-page tables, ordered table segments, heading inheritance,
-- and additive nullable foreign keys on structured_tables and chunks.
-- Reversible and preserves all existing rows.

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

CREATE INDEX IF NOT EXISTS idx_structured_tables_logical_id
    ON structured_tables (logical_table_id);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS logical_table_id UUID NULL REFERENCES logical_tables(logical_table_id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_chunks_logical_table_id
    ON chunks (logical_table_id);
