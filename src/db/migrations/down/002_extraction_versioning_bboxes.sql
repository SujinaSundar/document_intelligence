-- Rollback Epic 2: Remove extraction versioning pointers, bbox_json, validation_findings, and extraction_runs.
-- Note: Removes any non-current historical units/tables first so current rows stay cleanly intact.

DELETE FROM extracted_units eu
USING extraction_runs er
WHERE eu.extraction_run_id = er.run_id
  AND er.is_current = FALSE;

DELETE FROM structured_tables st
USING extraction_runs er
WHERE st.extraction_run_id = er.run_id
  AND er.is_current = FALSE;

ALTER TABLE chunks DROP COLUMN IF EXISTS extraction_run_id;
ALTER TABLE structured_tables DROP COLUMN IF EXISTS extractor;
ALTER TABLE structured_tables DROP COLUMN IF EXISTS confidence;
ALTER TABLE structured_tables DROP COLUMN IF EXISTS bbox_json;
ALTER TABLE structured_tables DROP COLUMN IF EXISTS extraction_run_id;
ALTER TABLE extracted_units DROP COLUMN IF EXISTS extraction_run_id;
ALTER TABLE page_manifest DROP COLUMN IF EXISTS current_run_id;

DROP TABLE IF EXISTS validation_findings;
DROP TABLE IF EXISTS extraction_runs;
