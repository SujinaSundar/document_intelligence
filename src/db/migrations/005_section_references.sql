-- Cross-references between sections of one PDF ("Note 10", "Annex C", a statement's Note column), linked to the
-- page range of the section they name. Additive; rebuilt from stored chunks and tables (src/indexing/references.py).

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
