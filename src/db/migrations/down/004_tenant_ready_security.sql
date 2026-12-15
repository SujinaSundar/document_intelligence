-- Rollback Epic 6: Drop audit_logs, tenant_id columns, and tenants table.

DROP TABLE IF EXISTS audit_logs;

ALTER TABLE ai_call_logs DROP COLUMN IF EXISTS tenant_id;
ALTER TABLE answers DROP COLUMN IF EXISTS tenant_id;
ALTER TABLE logical_tables DROP COLUMN IF EXISTS tenant_id;
ALTER TABLE processing_jobs DROP COLUMN IF EXISTS tenant_id;
ALTER TABLE sources DROP COLUMN IF EXISTS tenant_id;
ALTER TABLE threads DROP COLUMN IF EXISTS tenant_id;

DROP TABLE IF EXISTS tenants;
