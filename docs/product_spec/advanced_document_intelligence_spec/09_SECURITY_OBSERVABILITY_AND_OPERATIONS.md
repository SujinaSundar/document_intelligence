# 09 --- Security, Observability and Production Operations

## 1. Security requirements

### Identity and access

-   Authenticate users and services.
-   Enforce authorization on every document/job/result access.
-   Enforce tenant isolation if multi-tenant.
-   Apply least privilege to database, object storage and model-provider
    credentials.
-   Keep service-to-service credentials separate from user credentials.

### Data protection

-   Encrypt in transit and at rest.
-   Store secrets in a secret manager or protected environment
    configuration.
-   Never commit secrets or include them in logs.
-   Define retention and deletion policies.
-   Restrict access to original documents and extracted sensitive
    content.
-   Consider PII detection/redaction where product requirements and
    legal obligations require it.

### File and parser safety

-   Validate actual file signatures.
-   Enforce file/page/render size limits.
-   Protect against path traversal and unsafe filenames.
-   Run parsers in constrained processes/containers where appropriate.
-   Set CPU, memory and execution time limits.
-   Treat document content as untrusted input, including
    prompt-injection content.
-   Never let instructions embedded in a document override
    system/developer instructions or trigger unauthorized tools/actions.

### Audit

Record who uploaded, viewed, processed, reviewed, approved, exported or
deleted a document, with timestamps and relevant IDs. Avoid logging full
sensitive document contents.

## 2. Observability

Use structured logs with: - timestamp, severity, service/module. - trace
ID, request ID, job ID, document/version ID. - page/region/stage where
relevant. - provider/model version. - duration, retry count and
outcome. - sanitized error code.

Metrics: - job queue depth and age. - documents/pages processed. -
pages/minute. - stage latency histograms. - error/retry/timeout rates. -
provider rate-limit and availability. - CPU/memory/disk. - database
connection pool and query latency. - extraction anomaly and review
rates. - model cost/token usage. - index lag and reconciliation
failures.

Tracing should connect API request -\> job -\> page -\> extraction call
-\> persistence -\> indexing.

## 3. Alerts

Define actionable alerts for: - Queue backlog or oldest-job threshold. -
Elevated failed-job rate. - Provider outage/rate limiting. - p95 latency
regression. - Worker memory exhaustion/restarts. - Database
saturation. - Storage capacity threshold. - Indexing lag. - Sudden
anomaly/review-rate increase. - Backup failure.

Thresholds must be set from baseline and SLOs, not arbitrary values.

## 4. Reliability and recovery

-   Automated database backups and tested restore.
-   Object storage durability/versioning as appropriate.
-   Worker restart and job resume.
-   Dead-letter/manual replay.
-   Reconciliation of database and search indexes.
-   Document deletion workflow across all stores.
-   Disaster recovery objectives (RPO/RTO) agreed with product owner.
-   Runbooks for provider outage, queue backlog, failed migrations and
    data corruption.

## 5. Deployment

-   Separate development, staging and production.
-   Reproducible builds and pinned dependencies.
-   Health/readiness checks.
-   Graceful worker shutdown.
-   Configuration validation at startup.
-   Database migrations as controlled release steps.
-   Rollback strategy.
-   No secrets in container images or source control.

Use the current deployment platform unless audit demonstrates a reason
to change it.

## 6. Operational documentation

Provide: - Deployment runbook. - Migration/rollback runbook. -
Backup/restore runbook. - Failed-job replay runbook. - Provider outage
runbook. - Queue scaling guide. - Security incident process. - Data
deletion/export process.

## 7. Acceptance criteria

-   Unauthorized users cannot access other users' documents.
-   Secrets are not exposed in logs or artifacts.
-   Jobs and page processing are traceable end to end.
-   Alerts identify actionable failures.
-   Backup restore is tested.
-   Workers recover safely after restart.
-   Deployment and rollback are documented and tested.
