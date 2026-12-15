# 10 --- Testing, Evaluation and Release Gates

## 1. Objective

Prove that the system is correct, reliable, faster where optimized,
secure and safe to release.

## 2. Ground-truth corpus

Create a legally approved, access-controlled benchmark corpus with
manually verified annotations. Include diverse document classes and
difficult pages: - Native text. - Scanned and low-quality scans. -
Vector-outlined tables. - Multi-level and merged headers. - Sparse
tables and intentional blank cells. - Shifted-column examples. -
Cross-page tables. - Timelines and schedules. - Colored matrices and
legends. - Charts and diagrams. - Rotated pages. - Mixed layouts and
multi-column pages. - Very large documents.

Store annotation schema, annotator instructions, adjudication rules and
dataset version. Keep a holdout set that is not used for prompt/model
tuning.

## 3. Metrics

### Text

-   Character Error Rate (CER).
-   Word Error Rate (WER).
-   Text block/reading-order accuracy.

### Tables

-   Table detection precision/recall.
-   Cell content accuracy.
-   Row/column structure accuracy.
-   Header hierarchy accuracy.
-   Merged-cell/span accuracy.
-   Blank-cell classification accuracy.
-   Cross-page continuation precision/recall and F1.

### Visual structures

-   Chart element/label extraction accuracy.
-   Timeline activity and milestone accuracy.
-   Matrix color/legend mapping accuracy.

### End-to-end

-   Page coverage/completeness.
-   Provenance coverage.
-   Validation precision/recall.
-   Human correction rate.
-   Reprocessing success.
-   p50/p95 latency.
-   Pages/minute.
-   Cost/page.
-   Job success rate.

Define metric computation precisely. Do not compare incompatible
datasets or definitions.

## 4. Test layers

-   Unit tests for parsers, normalizers, validators and state
    transitions.
-   Contract tests for provider adapters and APIs.
-   Integration tests for DB, object store, queue and indexing.
-   Golden-file regression tests for representative pages.
-   End-to-end tests for upload-to-search.
-   Load tests for concurrent documents.
-   Soak tests for long-running stability.
-   Fault-injection tests for provider, DB, worker and storage failures.
-   Security tests for authorization, file validation and prompt
    injection.
-   Migration tests on a production-like copy.

## 5. Required edge cases

-   Empty/corrupt PDF.
-   Password-protected PDF.
-   Extremely large page/image.
-   Missing fonts.
-   Rotated page.
-   Blank page.
-   Page render failure.
-   OCR timeout.
-   Vision provider 429/5xx.
-   Malformed model output.
-   Partial batch failure.
-   DB unavailable during persistence.
-   Worker killed mid-stage.
-   Duplicate upload/process request.
-   Concurrent reprocess of same page.
-   Cross-page table segment changed after approval.
-   Source document replaced with a new version.

## 6. Proposed initial quality targets

These are proposed targets, not achieved results or universal industry
standards. Tune them after baseline and risk review.

  -----------------------------------------------------------------------
  Metric                                                   Initial target
  ------------------------------ ----------------------------------------
  Page processing coverage               100% accounted for (processed or
                                   explicitly failed/skipped with reason)

  Critical field accuracy                                         \>= 99%

  Table cell accuracy on                                          \>= 98%
  supported benchmark            

  Row/column alignment accuracy                                   \>= 99%

  Cross-page link precision                                       \>= 99%

  Source provenance coverage           100% for persisted extracted facts

  Duplicate logical records on                                          0
  retry                          

  Unauthorized cross-tenant                                             0
  access                         

  Silent page loss                                                      0
  -----------------------------------------------------------------------

Do not claim a target is met without benchmark evidence. For high-risk
documents, require human approval or stronger thresholds.

## 7. Performance acceptance

Compare baseline and candidate on the same hardware/provider/corpus.
Report: - Total and stage-level duration. - p50/p95. - Pages/minute. -
Model calls/tokens/cost. - CPU/RAM/GPU. - Failure/retry rates. - Quality
metrics.

A performance improvement is accepted only if quality remains within
approved tolerance and no content is silently lost.

## 8. Release gates

### Gate A --- Functional

All critical workflows pass; no known data-loss defect.

### Gate B --- Quality

Gold-set metrics meet approved targets; regressions reviewed.

### Gate C --- Reliability

Retries, resume, cancellation and recovery tests pass.

### Gate D --- Performance

Load and soak tests meet agreed SLOs.

### Gate E --- Security

Authorization, tenant isolation, secrets and file-safety checks pass.

### Gate F --- Operations

Monitoring, alerts, backups, restore and runbooks are ready.

## 9. Release report

Include: - Build/commit and environment. - Test suite results. - Dataset
version. - Quality metrics and confidence intervals where applicable. -
Before/after performance. - Known limitations. - Security findings. -
Migration and rollback status. - Explicit release recommendation.
