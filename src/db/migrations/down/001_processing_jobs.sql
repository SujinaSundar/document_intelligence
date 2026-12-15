-- Rollback Epic 1: Drop per-page checkpoints and durable processing jobs tables.
DROP TABLE IF EXISTS job_page_checkpoints;
DROP TABLE IF EXISTS processing_jobs;

