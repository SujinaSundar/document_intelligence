# 01 --- Current-State Audit and Gap Analysis

## Objective

Establish an accurate, evidence-backed understanding of the existing
working system before changing it.

## 1. Repository and runtime inventory

Record: - Language/runtime versions. - Backend and frontend
frameworks. - Application entry points. - Service/module boundaries. -
Dependency manifests and lockfiles. - Container and deployment files. -
Configuration sources and secret-management method. - External services
and model providers. - Scheduled jobs, workers and queues.

Do not print secret values. Report variable names and whether they are
configured.

## 2. Existing capability inventory

For each capability, record status, implementation location, tests,
known limitations and operational evidence: - Upload and file
validation. - Document registry and deduplication. - PDF parsing and
rendering. - Native text extraction. - OCR. - Layout detection. - Table
extraction. - Vector graphics handling. - Chart and timeline
extraction. - Colored matrix interpretation. - Cross-page structure
linking. - Vision model extraction. - Schema validation. - Anomaly
detection. - Selective reprocessing. - PostgreSQL persistence. -
Object/file storage. - Search/vector indexing. - RAG integration. -
Authentication/authorization. - Monitoring and alerting.

Use the status labels: `Existing`, `Partial`, `Missing`,
`Not Applicable`, `Needs Decision`.

## 3. End-to-end trace

Trace one real document from upload to final answer: 1. Upload request.
2. File storage and metadata creation. 3. Job creation. 4. PDF
inspection and rendering. 5. Page routing. 6. Extraction calls. 7.
Normalization. 8. Validation and anomaly handling. 9. Database writes.
10. Indexing/chunking. 11. Retrieval and answer generation.

For every step record module/function, input/output schema, failure
behavior, latency and persistence effects.

## 4. Database audit

Inspect actual migrations and schema. Document: - Tables, columns,
constraints and foreign keys. - Primary keys and uniqueness. - Indexes
and query patterns. - Transaction boundaries. - Cascading deletes. -
JSON/JSONB usage. - Large payload storage. - Connection pool
configuration. - Migration history and rollback feasibility.

Check for: - Duplicate document/page records. - Orphaned extraction
records. - Page-number convention inconsistencies (zero-based vs
one-based). - Unversioned overwrites. - Missing source references. -
Race conditions during concurrent processing.

## 5. Reliability audit

Test and document: - Worker/process restart during extraction. - API
timeout. - Model provider rate limit. - Invalid model JSON. - Corrupt or
password-protected PDF. - Page render failure. - Database unavailable. -
Duplicate upload. - Retry after partial completion. - User
cancellation. - Disk exhaustion / large file. - Concurrent processing of
same document.

## 6. Performance audit

Measure each stage separately. Do not infer bottlenecks from total
duration alone.

Required metrics: - Total wall-clock time. - Time per page and per
stage. - p50/p95 latency. - Pages/minute. - Model calls/page. -
Tokens/page and cost/page, if applicable. - Render resolution and image
size. - CPU, memory, GPU, disk and network. - DB query time and
connection wait. - Queue wait time and worker utilization. - Retry and
timeout rates.

Run cold-cache and warm-cache measurements separately where relevant.

## 7. Extraction quality audit

Build a representative corpus containing: - Text-heavy pages. - Scanned
pages. - Vector-only pages. - Dense and sparse tables. - Multi-level
headers and merged cells. - Tables continuing across pages. - Timelines
and schedules. - Colored matrices. - Charts and diagrams. - Rotated and
mixed-size pages. - Low-resolution and noisy pages.

Manually annotate a gold-standard subset. Compare extraction output at
character, word, cell, row/column, structure and semantic levels.

Known issue examples to include if still available: -
shifted_or_empty_column. - sparse_generic_header_table. -
high_vector_chart_fragments. - colored matrix inconsistencies. -
page-to-page table continuation failures.

## 8. Audit deliverables

Produce: - `CURRENT_STATE.md` - `MODULE_INVENTORY.md` -
`DATABASE_AUDIT.md` - `PERFORMANCE_BASELINE.md` -
`QUALITY_BASELINE.md` - `RISK_REGISTER.md` - Current architecture
diagrams. - Requirements traceability matrix.

Each finding must include evidence: file path and symbol, SQL/migration
reference, test output, log/trace or benchmark result.

## 9. Audit acceptance criteria

-   No uninspected critical pipeline stage.
-   All external dependencies identified.
-   Existing behavior and known issues reproduced or explicitly marked
    unverified.
-   Baseline measurements reproducible.
-   No secrets copied into audit artifacts.
-   Every proposed change linked to an observed gap or approved product
    requirement.
