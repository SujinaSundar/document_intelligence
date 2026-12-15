-- Epic 6: Tenant-ready data isolation (default single-tenant MVP) and security audit logging.
-- Additive, idempotent, and preserves all existing Financial.pdf records cleanly.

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
