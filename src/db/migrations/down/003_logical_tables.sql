-- Rollback Epic 3: Remove cross-page logical_tables and table_segments columns/tables.

ALTER TABLE chunks DROP COLUMN IF EXISTS logical_table_id;
ALTER TABLE structured_tables DROP COLUMN IF EXISTS logical_table_id;

DROP TABLE IF EXISTS table_segments;
DROP TABLE IF EXISTS logical_tables;
