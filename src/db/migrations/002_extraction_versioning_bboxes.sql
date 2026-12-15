-- Epic 2: Additive extraction versioning, immutable run history, validation_findings,
-- and direct persistence of structured_tables bounding boxes (bbox_json).
-- Additive, idempotent, and preserves all existing Financial.pdf data.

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

CREATE INDEX IF NOT EXISTS idx_extracted_units_run_id
    ON extracted_units (extraction_run_id);

ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS extraction_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE CASCADE;
ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS bbox_json JSONB;
ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION;
ALTER TABLE structured_tables
    ADD COLUMN IF NOT EXISTS extractor TEXT;

CREATE INDEX IF NOT EXISTS idx_structured_tables_run_id
    ON structured_tables (extraction_run_id);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS extraction_run_id UUID NULL REFERENCES extraction_runs(run_id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_chunks_run_id
    ON chunks (extraction_run_id);

-- Backfill initial version 1 current extraction_runs for any already-extracted pages
-- that do not yet have a current_run_id pointer.
DO $$
DECLARE
    rec RECORD;
    new_run_id UUID;
BEGIN
    FOR rec IN
        SELECT source_id, physical_page_num, selected_tool, escalated_to_vlm,
               ink_coverage_ratio, extracted_bbox_coverage, confidence, status
        FROM page_manifest
        WHERE current_run_id IS NULL
          AND status <> 'pending'
    LOOP
        SELECT run_id INTO new_run_id
        FROM extraction_runs
        WHERE source_id = rec.source_id
          AND physical_page_num = rec.physical_page_num
          AND is_current = TRUE
        LIMIT 1;

        IF new_run_id IS NULL THEN
            INSERT INTO extraction_runs (
                source_id, physical_page_num, version_num, selected_tool,
                escalated_to_vlm, status, ink_coverage_ratio, extracted_bbox_coverage,
                confidence, completeness_passed, issues_json, is_current, notes
            )
            VALUES (
                rec.source_id,
                rec.physical_page_num,
                1,
                COALESCE(rec.selected_tool, 'legacy'),
                COALESCE(rec.escalated_to_vlm, FALSE),
                rec.status,
                rec.ink_coverage_ratio,
                rec.extracted_bbox_coverage,
                rec.confidence,
                rec.status IN ('completed', 'escalated'),
                '[]'::jsonb,
                TRUE,
                'Backfilled baseline v1 from existing page_manifest'
            )
            ON CONFLICT (source_id, physical_page_num, version_num) DO NOTHING
            RETURNING run_id INTO new_run_id;

            IF new_run_id IS NULL THEN
                SELECT run_id INTO new_run_id
                FROM extraction_runs
                WHERE source_id = rec.source_id
                  AND physical_page_num = rec.physical_page_num
                ORDER BY version_num DESC
                LIMIT 1;
            END IF;
        END IF;

        IF new_run_id IS NOT NULL THEN
            UPDATE page_manifest
            SET current_run_id = new_run_id
            WHERE source_id = rec.source_id
              AND physical_page_num = rec.physical_page_num
              AND current_run_id IS NULL;

            UPDATE extracted_units
            SET extraction_run_id = new_run_id
            WHERE source_id = rec.source_id
              AND physical_page_num = rec.physical_page_num
              AND extraction_run_id IS NULL;

            UPDATE structured_tables
            SET extraction_run_id = new_run_id
            WHERE source_id = rec.source_id
              AND physical_page_num = rec.physical_page_num
              AND extraction_run_id IS NULL;

            UPDATE chunks
            SET extraction_run_id = new_run_id
            WHERE source_id = rec.source_id
              AND physical_page_num = rec.physical_page_num
              AND extraction_run_id IS NULL;
        END IF;
    END LOOP;
END $$;
