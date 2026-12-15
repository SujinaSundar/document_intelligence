# 06 --- Data Model, Persistence and Provenance

## 1. Objective

Persist original documents, page/region structures, extraction versions,
cross-page relationships, validation findings and downstream indexing
state without losing lineage.

This is a logical model. Antigravity must map it to the existing
database and avoid duplicate tables if equivalent structures already
exist.

## 2. Logical entities

### Document

Identity, owner/tenant, checksum, filename, MIME, size, source, created
time and lifecycle state.

### DocumentVersion

Immutable source version, storage URI, checksum, page count, metadata
and upload time.

### ProcessingJob

Job ID, document version, requested workflow, status, priority,
timestamps, retry count, cancellation and error summary.

### Page

Document version, one-based page number, dimensions, rotation, profile
and processing status.

### PageRegion

Page, region ID, bbox, coordinate system, region type and detection
provenance.

### ExtractionRun

Versioned run, strategy, provider/model/version, prompt/config version,
start/end, status, cost/usage metadata.

### ExtractedElement

Text block, heading, paragraph, figure, chart, table, caption, list,
etc.; source page/region and geometry.

### LogicalTable

Document version, logical identity, title/caption, structure and
validation state.

### TableSegment

Logical table, page, region, sequence, continuation decision and
confidence.

### TableRow / TableColumn / TableCell

Structured table content, spans, raw and normalized values, explicit
cell state and source lineage.

### ValidationFinding

Anomaly code, severity, evidence, source location, detector version,
status and resolution.

### ReviewTask / ReviewAction

Assigned review, reviewer, corrections, approval/rejection and audit
history.

### IndexingRecord

Extraction version, index target, status, version/checksum and retry
state.

## 3. Relationship overview

``` mermaid
erDiagram
  DOCUMENT ||--o{ DOCUMENT_VERSION : has
  DOCUMENT_VERSION ||--o{ PAGE : contains
  DOCUMENT_VERSION ||--o{ PROCESSING_JOB : processed_by
  PAGE ||--o{ PAGE_REGION : contains
  PAGE ||--o{ EXTRACTION_RUN : processed_in
  EXTRACTION_RUN ||--o{ EXTRACTED_ELEMENT : produces
  DOCUMENT_VERSION ||--o{ LOGICAL_TABLE : contains
  LOGICAL_TABLE ||--o{ TABLE_SEGMENT : spans
  PAGE ||--o{ TABLE_SEGMENT : contains
  TABLE_SEGMENT ||--o{ TABLE_ROW : contains
  TABLE_ROW ||--o{ TABLE_CELL : contains
  PAGE ||--o{ VALIDATION_FINDING : has
  EXTRACTION_RUN ||--o{ VALIDATION_FINDING : produces
  VALIDATION_FINDING ||--o| REVIEW_TASK : may_create
```

## 4. Cross-page table persistence

A table split across pages must have a persistent logical identity and
explicit segment relationships.

Example relational shape:

``` text
logical_tables
  id, document_version_id, title, status

table_segments
  id, logical_table_id, page_id, region_id,
  segment_order, continuation_method,
  continuation_confidence, validation_status

table_rows
  id, table_segment_id, local_row_index, global_row_index

table_cells
  id, table_row_id, column_index, raw_value,
  normalized_value, cell_state, bbox, provenance
```

The `logical_table_id` links segments. Each segment still references its
own page and region. Do not move all rows to a synthetic page or lose
original page numbers.

## 5. Versioning and immutability

-   Original document versions are immutable.
-   Extraction runs are append-only historical records.
-   A document version may have multiple extraction runs.
-   Mark one extraction as current/approved using a controlled pointer
    or status.
-   Never overwrite raw extraction output with normalized output.
-   Store prompt, model, extractor and schema versions.
-   Record why a new extraction was triggered.

## 6. Idempotency and transactions

-   Use stable idempotency keys for upload and processing requests.
-   Enforce uniqueness at the database level.
-   Use transactions for related persistence operations.
-   Use upsert only with a well-defined natural/unique key.
-   Ensure retries cannot duplicate pages, cells, logical tables or
    index entries.
-   Use optimistic locking or row-level locking where concurrent updates
    can conflict.

## 7. Indexing consistency

Index only the intended approved extraction version. Store index version
and source extraction ID. Deletion/replacement must be explicit and
retryable. If database and external index updates cannot share a
transaction, use an outbox or reconciliation process.

## 8. Migrations

-   Additive first.
-   Backfill in batches.
-   Validate row counts and referential integrity.
-   Deploy code compatible with old and new schema during transition.
-   Include rollback or forward-repair instructions.
-   Never run destructive migrations without explicit approval and
    verified backup.

## 9. Acceptance criteria

-   Every extracted value has document/version/page provenance.
-   Cross-page table segments have stable logical links.
-   Extraction history is retained.
-   Reprocessing is idempotent.
-   Approved/current extraction is unambiguous.
-   Database constraints enforce critical uniqueness and relationships.
-   Index records can be reconciled with source extraction versions.
