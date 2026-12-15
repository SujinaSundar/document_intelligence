# 11 --- Implementation Backlog and Work Breakdown

## How to use

Antigravity must convert these epics into repository-specific tasks only
after completing the audit. Add actual module paths, dependencies,
estimates and acceptance tests. Do not assume every task is required;
mark existing capabilities and avoid duplication.

## Epic 0 --- Discovery and baseline (blocking)

-   [ ] Map repository, runtime and dependencies.
-   [ ] Trace upload-to-index pipeline.
-   [ ] Inventory extraction adapters and prompts.
-   [ ] Audit database and migrations.
-   [ ] Reproduce known PDF failures.
-   [ ] Build benchmark corpus and baseline.
-   [ ] Publish current-state diagrams and risk register.

## Epic 1 --- Durable processing foundation

-   [ ] Define job state machine.
-   [ ] Add/verify idempotency keys.
-   [ ] Add/verify stage checkpoints.
-   [ ] Implement bounded retries/backoff.
-   [ ] Add cancellation and resume semantics.
-   [ ] Add failed-job replay/manual recovery.
-   [ ] Verify duplicate-safe persistence.

## Epic 2 --- Profiling and adaptive routing

-   [ ] Profile document/page metadata.
-   [ ] Classify page types and complexity.
-   [ ] Define routing policy and configuration.
-   [ ] Route native-text pages efficiently.
-   [ ] Route scanned pages to OCR.
-   [ ] Route complex regions to vision/table tools.
-   [ ] Record strategy and provider provenance.

## Epic 3 --- Structural extraction

-   [ ] Preserve reading order and geometry.
-   [ ] Improve table boundary detection.
-   [ ] Reconstruct rows, columns, spans and headers.
-   [ ] Distinguish intentional blanks from missed cells.
-   [ ] Implement timeline extraction.
-   [ ] Implement chart/diagram extraction where required.
-   [ ] Implement colored matrix and legend interpretation.
-   [ ] Add region crop coordinate mapping.

## Epic 4 --- Cross-page intelligence

-   [ ] Detect candidate continuation segments.
-   [ ] Score continuation using multiple evidence signals.
-   [ ] Persist logical table and segment relationships.
-   [ ] Preserve page/region/cell provenance.
-   [ ] Support ambiguous review.
-   [ ] Support safe unlink/relink.
-   [ ] Recompute logical table view after segment changes.

## Epic 5 --- Validation and review

-   [ ] Structural validators.
-   [ ] Semantic/business-rule validators.
-   [ ] Visual comparison workflow.
-   [ ] Confidence calibration.
-   [ ] Versioned anomaly taxonomy.
-   [ ] Selective reprocessing.
-   [ ] Human review and audit trail.
-   [ ] Quality dashboard.

## Epic 6 --- Data and integration

-   [ ] Map logical data model to existing schema.
-   [ ] Add reversible migrations if needed.
-   [ ] Preserve immutable source and extraction versions.
-   [ ] Add API contracts and OpenAPI docs.
-   [ ] Ensure index lineage and reconciliation.
-   [ ] Preserve table structure in RAG context.
-   [ ] Add source-grounded retrieval references.

## Epic 7 --- Performance and scale

-   [ ] Add per-stage instrumentation.
-   [ ] Identify dominant bottlenecks.
-   [ ] Remove redundant rendering/inference.
-   [ ] Add deterministic caching.
-   [ ] Add bounded worker concurrency/backpressure.
-   [ ] Optimize DB writes/queries.
-   [ ] Add capacity/load tests.
-   [ ] Report cost and throughput improvements.

## Epic 8 --- Production hardening

-   [ ] Authentication/authorization audit.
-   [ ] Tenant isolation.
-   [ ] File parser/resource limits.
-   [ ] Prompt-injection defenses for document content.
-   [ ] Structured logs, metrics and traces.
-   [ ] Alerts and dashboards.
-   [ ] Backup/restore and disaster recovery.
-   [ ] Deployment and rollback runbooks.

## Epic 9 --- Release

-   [ ] Functional and regression suite passes.
-   [ ] Gold-set quality targets pass.
-   [ ] Load/soak/failure tests pass.
-   [ ] Security review passes.
-   [ ] Migration and rollback tested.
-   [ ] Documentation and known limitations published.
-   [ ] Release report approved.

## Priority rules

P0: Data loss, security, incorrect persistence, duplicate processing,
silent page omission. P1: Extraction correctness for core document
types, provenance, cross-page linking, resumability. P2: Performance
optimization and operator experience. P3: Additional document types and
advanced analytics.

## Required task format

For every task: - Requirement ID. - Current status. - Evidence and
affected files. - Proposed minimal change. - Dependencies. - Risks and
rollback. - Tests. - Acceptance criteria. - Before/after metric if
performance or quality is affected.
