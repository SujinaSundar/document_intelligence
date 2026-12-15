# 05 --- Quality, Validation and Human Review

## 1. Objective

Make extraction quality measurable and prevent syntactically valid but
factually or structurally incorrect output from entering trusted
downstream indexes.

## 2. Validation layers

### A. File/document validation

-   File readable and page count stable.
-   No page silently omitted.
-   Metadata and checksum consistent.

### B. Structural validation

-   Required schema fields present.
-   Table row/column counts plausible.
-   Cell coordinates within page/table bounds.
-   Header and cell relationships valid.
-   Spans do not overlap incorrectly.
-   Cross-page segment order valid.

### C. Content validation

-   Date and number formats valid.
-   Units recognized or flagged.
-   Duplicate or conflicting values detected.
-   OCR/text anomalies detected.
-   Raw text retained.

### D. Semantic validation

-   Values consistent with headers and units.
-   Date sequences and totals checked only where domain rules justify
    it.
-   Entity references consistent.
-   Cross-page continuation compatible.
-   Legend-to-color interpretation supported.

### E. Visual validation

-   Compare extracted structure with source page/region.
-   Detect missing regions, clipped text and alignment drift.
-   Route uncertain regions for human review.

## 3. Confidence model

Do not treat a model-provided confidence number as calibrated truth.
Maintain distinct signals: - OCR confidence. - Layout/structure
confidence. - Cell assignment confidence. - Semantic validation
result. - Cross-page link confidence. - Provider/model self-reported
confidence.

Calibrate confidence on labeled examples. Use risk tiers: - High
confidence + low impact: automated acceptance if all hard checks pass. -
Medium confidence or conflicting signals: review or secondary
extraction. - Low confidence/high impact: mandatory review or unresolved
status.

Thresholds must be empirically tuned by document class and error cost.

## 4. Anomaly taxonomy

Support versioned anomaly codes, including: -
`shifted_or_empty_column` - `sparse_generic_header_table` -
`high_vector_chart_fragments` - `missing_header` -
`unexpected_row_count` - `column_count_mismatch` - `duplicate_cells` -
`cell_outside_table_bounds` - `invalid_date_sequence` -
`cross_page_continuation_ambiguous` - `low_resolution_region` -
`ocr_low_confidence` - `color_legend_unresolved` -
`chart_axis_unreadable` - `page_not_processed`

Each finding must include severity, source location, evidence, detector
version, timestamp and recommended action.

## 5. Selective reprocessing

Reprocess only affected page/region/stage when safe: - Preserve prior
extraction version. - Record reason and triggering anomaly. - Use a
different strategy or improved parameters when appropriate. - Avoid
repeating an identical failing call without a reason. - Re-run dependent
validation. - Update current approved pointer transactionally. - Keep
rollback path.

Reprocessing must be idempotent and must not create duplicate logical
tables, cells or index entries.

## 6. Human review

Build a review workflow for: - Source document/page/region preview. -
Extracted table or structure view. - Highlighted uncertain cells and
anomaly evidence. - Edit/correct/approve/reject actions. - Reviewer
identity, timestamp and change history. - Re-run validation after
correction. - Feedback export for evaluation and model improvement.

Do not use human review as a substitute for fixing systematic extraction
failures.

## 7. Quality dashboard

Show: - Documents/pages processed. - Accepted/review/rejected counts. -
Anomaly rates by type and document class. - Table cell and alignment
accuracy. - Cross-page link accuracy. - Reprocessing rate. - Human
correction rate. - Latency and cost. - Regression trend by
extractor/model version.

## 8. Acceptance criteria

-   Hard structural violations block approval.
-   Uncertain content is visibly flagged.
-   Anomaly findings are traceable and reproducible.
-   Reprocessing preserves history and avoids duplicates.
-   Human corrections are auditable.
-   Approved downstream content has passed required quality gates.
