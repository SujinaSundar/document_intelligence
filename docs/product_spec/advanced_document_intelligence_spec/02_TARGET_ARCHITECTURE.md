# 02 --- Target Architecture and System Design

## 1. Design goals

The architecture must be: - Correct before fast; optimize without
sacrificing content. - Modular, with explicit contracts. - Asynchronous
for long-running document jobs. - Idempotent and resumable. - Observable
at document, page, region and stage level. - Storage-efficient and
cost-aware. - Deployable as a modular monolith initially, with service
extraction only when justified by scale or ownership boundaries.

## 2. Logical architecture

``` mermaid
flowchart TD
  A[Clients / API] --> B[Ingestion Gateway]
  B --> C[Document Registry + Object Storage]
  B --> D[Job Orchestrator]
  D --> E[Document Profiler]
  E --> F[Page Router]
  F --> G[Native Text / Geometry Extractor]
  F --> H[OCR Engine]
  F --> I[Table & Layout Engine]
  F --> J[Vision / Multimodal Extractor]
  G --> K[Normalization & Reconstruction]
  H --> K
  I --> K
  J --> K
  K --> L[Quality & Validation Engine]
  L -->|Pass| M[Versioned Persistence]
  L -->|Review| N[Human Review Queue]
  L -->|Fail| O[Selective Reprocessing]
  N --> M
  O --> F
  M --> P[Search / Vector / Graph Indexes]
  P --> Q[RAG / Analytics / Applications]
  R[Observability, Security, Policy] -.-> B
  R -.-> D
  R -.-> F
  R -.-> L
  R -.-> M
```

## 3. Component responsibilities

### Ingestion gateway

Validate file type, size, checksum, access policy and upload
completeness. Store original bytes immutably. Create a document record
and idempotent processing job.

### Document registry

Own document identity, tenant/owner, checksum, source metadata, version,
lifecycle state and storage pointer.

### Job orchestrator

Manage durable job state, stage dependencies, retries, cancellation,
concurrency limits and resume. Use the existing queue/workflow
technology if adequate.

### Document profiler

Extract metadata and classify document/page characteristics: native text
availability, image coverage, vector density, page dimensions, rotation,
language and likely layout classes.

### Page router

Select an extraction strategy per page or region based on profile,
quality requirements, cost and observed confidence. Support escalation
and fallback.

### Extraction adapters

Provide provider-neutral interfaces for native text, OCR,
geometry/layout, table, vision and specialized chart/matrix extractors.

### Normalization and reconstruction

Convert provider-specific outputs to a canonical schema. Preserve
coordinates, order, structure, source references and uncertainty.

### Quality engine

Run structural, semantic, visual and cross-page checks. Emit findings
with severity and evidence.

### Human review

Present source region beside extracted structure, allow corrections,
approvals and audit history. Review should be risk-based, not mandatory
for every page.

### Persistence and indexing

Persist immutable source, versioned extraction output and lineage. Index
only approved/eligible versions. Index updates must be retryable and
idempotent.

## 4. Deployment topology

Start with the simplest topology supported by the current product: - API
process. - Durable background worker(s). - PostgreSQL. - Object storage
(local in development; managed object store in production). - Optional
cache/queue only when needed.

Scale workers horizontally using bounded concurrency. Do not require
Kubernetes or microservices unless measured workload, availability
requirements or team operations justify them.

## 5. Key architectural decisions

Antigravity must create ADRs for: - Queue/orchestrator selection. -
Object storage choice. - OCR and vision provider strategy. - Page
routing approach. - Canonical extraction schema. - Cross-page linking
strategy. - Vector/graph indexing strategy. - Tenant isolation and
authorization. - Deployment and scaling model.

For each ADR include context, options, decision, rationale, cost,
operational burden, risks and rollback.

## 6. Canonical extraction contract

Every extracted item should carry, where applicable: - `document_id` -
`document_version_id` - `processing_job_id` - `extraction_version_id` -
`page_number` (explicit one-based convention in APIs) - `region_id` -
`bbox` and coordinate system - `element_type` - `content` -
`structure` - `source_method` - `model/provider/version` - `confidence`
and confidence type - `validation_status` - `created_at`

Do not assume confidence scores from different providers are comparable.
Calibrate them against labeled data.

## 7. Reliability patterns

-   At-least-once job delivery with idempotent stage execution.
-   Durable checkpoints after completed stages.
-   Bounded retries with exponential backoff and jitter.
-   Provider-specific rate limits and circuit breakers.
-   Dead-letter or failed-job review path.
-   Explicit cancellation semantics.
-   Transactional persistence of related records.
-   Outbox/event pattern only if needed to prevent DB/event
    inconsistency.

## 8. Architecture acceptance criteria

-   Every component has a single clear responsibility.
-   No duplicate infrastructure without a justified ADR.
-   Every page and extracted item traces to the source.
-   Failed jobs can resume safely.
-   API and database changes are backward-compatible or have a migration
    plan.
-   Architecture diagrams match actual implemented code after delivery.
