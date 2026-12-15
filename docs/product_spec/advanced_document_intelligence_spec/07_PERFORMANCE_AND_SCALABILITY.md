# 07 --- Performance and Scalability Engineering

## 1. Objective

Reduce end-to-end processing time and cost while maintaining or
improving measured extraction quality.

No speed target is valid until the baseline is measured on
representative documents.

## 2. Instrument before optimizing

Capture per-stage timings: - Upload/validation. - PDF metadata
inspection. - Rendering. - Profiling/classification. - Native
extraction. - OCR. - Vision/model calls. - Table/layout
reconstruction. - Post-processing. - Validation. - Persistence. -
Indexing.

Also capture: - p50/p95/p99 latency. - Pages/minute and
documents/hour. - Queue wait time. - Worker utilization. - CPU, RAM,
GPU, disk and network. - Database query and pool wait. - Model calls,
tokens and cost. - Retry, timeout and failure rates.

## 3. Optimization strategy

### A. Avoid unnecessary work

-   Profile pages before expensive extraction.
-   Route simple pages to native extraction.
-   Use OCR only where required.
-   Use vision only for complex pages/regions or validation.
-   Avoid reprocessing unchanged pages.
-   Avoid duplicate rendering and model calls.

### B. Region-based processing

-   Detect relevant regions.
-   Crop at sufficient resolution.
-   Preserve coordinate transforms.
-   Process only regions that require expensive inference.
-   Reconcile region output with page-level layout.

### C. Cache safely

Cache rendered pages, profiles and deterministic intermediate outputs.
Cache key must include source checksum, page/region, rendering settings,
extractor/model version and relevant configuration. Never reuse stale
results after source or configuration changes.

### D. Bounded concurrency

-   Separate CPU-bound rendering/OCR from network-bound model calls.
-   Set per-provider concurrency and rate limits.
-   Bound queue size and memory usage.
-   Apply backpressure.
-   Tune worker count using load tests, not guesses.
-   Avoid unbounded `asyncio.gather` or uncontrolled thread/process
    pools.

### E. Batching

Batch only when provider supports it and batching improves measured
throughput/cost. Respect payload limits and failure isolation. A failed
batch should be recoverable at item level.

### F. Incremental processing

-   Checkpoint completed stages.
-   Resume from the earliest invalidated stage.
-   Reprocess only changed pages/regions.
-   Reuse validated unchanged results when source and extractor
    configuration match.

### G. Database optimization

-   Batch inserts where safe.
-   Add indexes based on observed query plans.
-   Avoid N+1 queries.
-   Use connection pooling and bounded transactions.
-   Keep large binary assets in object storage rather than database rows
    unless justified.

## 4. Capacity planning

Estimate: - Average and peak documents/day. - Pages/document
distribution. - Concurrent users and uploads. - Maximum file/page
size. - Expected retention. - Model/provider throughput limits. -
Storage growth. - Worker memory per page/job.

Calculate required workers and storage from observed benchmark data.
Include a safety margin and cost estimate.

## 5. Performance benchmark protocol

Use the same corpus, hardware, provider/model versions and quality
criteria for before/after comparisons.

Benchmark: - Small, medium and large documents. - Simple and complex
page mixes. - Cold and warm cache. - Single and concurrent jobs. -
Provider slowdowns and rate limiting. - Partial failures and resume.

Report both speed and quality. A faster run that loses cells/pages is a
failed optimization.

## 6. Suggested optimization order

1.  Find the dominant stage.
2.  Remove redundant work.
3.  Improve routing.
4.  Cache deterministic stages.
5.  Optimize rendering and image dimensions.
6.  Add bounded concurrency.
7.  Batch provider calls where beneficial.
8.  Optimize persistence and indexing.
9.  Consider infrastructure scaling only after profiling.

## 7. Acceptance criteria

-   Stage timings available for every job.
-   No unbounded concurrency.
-   Backpressure protects providers and infrastructure.
-   Resume avoids repeating successful stages.
-   Cache invalidation is correct.
-   Throughput improves on a fixed benchmark corpus.
-   Quality does not regress beyond approved tolerance.
-   Cost per page is measured and explainable.
