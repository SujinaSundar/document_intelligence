# 00 --- Master Execution Guide

## 1. Mission

Upgrade the existing working application into an enterprise-grade
Document Intelligence Platform (DIP). Optimize for correctness,
traceability, resilience, security, maintainability, throughput and
cost---not for architectural novelty.

The platform must handle complex PDFs, including: - Native text and
scanned pages. - Vector-outlined text, lines and tables. - Multi-column
and irregular layouts. - Multi-level headers, merged cells and sparse
tables. - Timelines, Gantt-like schedules and dependency diagrams. -
Colored matrices and legend-dependent semantics. - Charts, figures,
captions and callouts. - Rotated pages, mixed page sizes and mixed
content. - Tables continuing across multiple pages. - Large files and
mixed-format document packages.

## 2. Non-negotiable rules

1.  **Audit first; code second.** Do not edit production code during
    discovery.
2.  **Preserve working behavior.** No wholesale rewrite unless evidence
    shows it is necessary and an approved migration plan exists.
3.  **No speculative infrastructure.** Do not add Kafka, Kubernetes,
    microservices, a graph database, a second vector store, or a new
    orchestration framework merely because they appear in a reference
    architecture. Justify each by measured needs.
4.  **One source of truth.** Reuse existing frameworks and stores where
    they meet requirements.
5.  **Evidence over claims.** Record commands, test results, benchmark
    inputs, outputs and commit references.
6.  **No silent data loss.** Preserve originals and prior extraction
    versions; use versioned replacement or rollback.
7.  **No invented extraction.** Unknown or uncertain values must remain
    unknown and be flagged, not guessed.
8.  **No destructive migrations.** Use additive, reversible database
    migrations and backups.
9.  **Secure by default.** Never log secrets or raw sensitive document
    content unnecessarily.
10. **Incremental delivery.** Each workstream must leave the application
    runnable and testable.

## 3. Phase gates

### Phase 0 --- Repository discovery (no code changes)

Inspect: - Repository tree and entry points. - Backend/frontend
architecture and service boundaries. - Existing ingestion and extraction
flow, including `VisionLLMExtractor`, OCR, table, chart, matrix and
anomaly modules where present. - Existing PDF rendering, page image
generation and resolution settings. - All prompts, model providers,
model names, API usage and response schemas. - Database schema,
migrations, indexes, transaction boundaries and persistence logic. -
Queue, worker, concurrency and retry mechanisms. - API endpoints,
authentication and authorization. - Docker, deployment configuration and
environment variables (never reveal secret values). - Tests, fixtures,
logs and operational documentation.

Deliver: - Current-state component diagram. - End-to-end sequence
diagram. - Data model diagram. - Module inventory and dependency map. -
Existing capabilities mapped to this specification. - Risks, unknowns
and technical debt. - Files/modules that must not be changed without
approval.

**Exit gate:** Audit is reviewed and accepted. No structural
implementation before this.

### Phase 1 --- Baseline and failure reproduction

Run the existing application and tests in a safe environment. Capture: -
Current extraction output for representative documents. - Page count and
page-level classifications. - End-to-end processing duration. -
Per-stage latency: upload, parsing/rendering, OCR/native extraction,
vision calls, post-processing, validation, persistence and indexing. -
CPU, memory, GPU (if applicable), network and database utilization. -
API requests, token usage and cost estimates where available. - Retry
counts, failures, timeouts and duplicate records. - Extraction quality
against manually verified ground truth.

Reproduce known issues, including shifted/empty columns, sparse headers,
fragmented vector charts and colored matrix reconciliation. Distinguish
actual blank cells from extraction omissions.

**Exit gate:** Reproducible baseline report and representative
regression corpus.

### Phase 2 --- Target design and decision record

Produce: - Target architecture and component responsibilities. -
Current-to-target migration map. - Data schema changes and
migration/rollback plan. - API compatibility plan. - Model/provider
selection rationale. - Performance hypotheses and benchmark plan. -
Security threat assessment. - ADRs (Architecture Decision Records) for
material choices.

**Exit gate:** Target design approved before high-risk changes.

### Phase 3 --- Foundational reliability

Prioritize: - Job lifecycle and resumability. - Idempotency and
duplicate prevention. - Versioned extraction results. - Structured logs,
metrics and trace IDs. - Timeouts, bounded retries and
dead-letter/manual recovery. - Database transaction and consistency
improvements. - Safe file handling and resource limits.

### Phase 4 --- Extraction quality

Implement in this order, based on audit findings: 1. Page profiling and
routing. 2. Coordinate-aware text/layout extraction. 3. Table boundary
and structure reconstruction. 4. Cross-page table continuation. 5.
Timeline/chart/matrix extraction. 6. Region-based high-resolution
extraction. 7. Semantic normalization and source lineage.

Do not route every page to a vision model by default. Use the least
expensive method that meets the quality target, with escalation for
difficult pages.

### Phase 5 --- Quality and review

Implement: - Structural validation. - Visual comparison and region
verification. - Semantic/business-rule checks. - Confidence
calibration. - Risk-based human review. - Selective reprocessing and
regression checks.

### Phase 6 --- Performance and scale

Optimize only after profiling. Use bounded concurrency, batching,
caching, adaptive routing, incremental processing and resource controls.
Preserve quality gates.

### Phase 7 --- Production hardening

Complete security, observability, backup/restore, deployment,
load/failure testing and operational runbooks.

### Phase 8 --- Release and handover

Deliver: - Deployment artifacts and instructions. - Migration and
rollback runbooks. - Test and benchmark reports. - Known limitations. -
SLOs and alert thresholds. - Operator and developer documentation.

## 4. Required Antigravity work protocol

For each task: 1. State the observed problem and evidence. 2. Identify
affected modules and dependencies. 3. Propose the smallest safe change.
4. List risks and rollback. 5. Implement. 6. Run targeted tests. 7. Run
relevant regression tests. 8. Record before/after metrics. 9. Update
documentation and status.

Do not mix unrelated refactors into a bug fix.

## 5. Definition of done

A feature is complete only when: - Requirements and behavior are
documented. - Code is typed, modular and maintainable. - Errors are
explicit and actionable. - Logs contain correlation IDs without leaking
secrets. - Tests cover success, edge, malformed and failure paths. -
Existing functionality passes regression tests. - Data migrations are
reversible or have a documented recovery strategy. - Performance impact
is measured. - Provenance is preserved. - Acceptance criteria are
demonstrated with evidence.

## 6. Stop conditions

Stop and request human approval if: - A change requires destructive data
migration. - Existing behavior cannot be preserved. - A new paid
provider/service is required. - Security or privacy boundaries are
unclear. - Baseline tests are already failing and ownership is
unknown. - Accuracy regresses beyond the approved tolerance. - A
proposed optimization risks dropping pages, cells or source references.

## 7. Final instruction to Antigravity

Treat this specification as a product requirements baseline. Adapt it to
the actual repository after discovery. Mark each requirement as
`Existing`, `Partial`, `Missing`, `Not Applicable` or `Needs Decision`.
Do not implement duplicate capabilities. Produce an implementation plan
with file-level changes and acceptance tests before coding.
