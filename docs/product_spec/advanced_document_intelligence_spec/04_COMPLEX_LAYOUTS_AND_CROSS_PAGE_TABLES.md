# 04 --- Complex Layouts and Cross-Page Structure

## 1. Objective

Preserve complex visual structures and relationships that are lost by
plain text extraction.

## 2. Canonical spatial model

Use a documented coordinate convention: - Page number is one-based in
external APIs. - Bounding box format: `{x0, y0, x1, y1}`. - Store
coordinate units and origin explicitly (e.g. normalized page coordinates
or PDF points). - Store page width, height, rotation and render
transform. - Convert crop coordinates back to source-page coordinates.

Never mix pixel coordinates and PDF-point coordinates without explicit
conversion metadata.

## 3. Table representation

A logical table contains: - `logical_table_id` - `document_version_id` -
caption/title and table metadata - ordered `table_segment` records -
header hierarchy - rows, columns and cells - source page/region
references - continuation confidence and validation status

A cell should support: - row and column index - row span and column
span - raw text and normalized value - bbox and coordinate system - fill
color/foreground color when meaningful - cell type (text, number, date,
symbol, blank, merged, unknown) - extraction method and confidence -
validation findings

Use explicit cell states such as `PRESENT`, `INTENTIONALLY_BLANK`,
`NOT_DETECTED`, `UNREADABLE`, `NOT_APPLICABLE`, `UNKNOWN`. Do not encode
all cases as an empty string or null without a status.

## 4. Cross-page table continuation

### Candidate detection

Consider: - Table touches bottom page boundary or continues at top of
next page. - Repeated or abbreviated header. - Similar column count and
x-coordinate geometry. - Compatible column widths. - Continued row
numbering. - "continued" or similar caption. - Sentence/row fragment
continuation. - Consistent table title, styling or surrounding context.

### Matching

Calculate a continuation score from multiple signals. Keep signal values
and decision reason. Do not merge solely on a model's unsupported
assertion.

### Data model

Represent: - One logical table. - Many ordered table segments. - Each
segment belongs to a specific page and region. - Rows/cells retain their
original segment/page references. - Segment order is explicit. -
Repeated headers are identified, not silently deleted. - Header
inheritance is represented as inherited metadata, not duplicated source
content.

### Example

``` text
LogicalTable T-123
  Segment 1 -> Document D, Page 176, Region R-1, order 1
  Segment 2 -> Document D, Page 177, Region R-2, order 2
  Segment 3 -> Document D, Page 178, Region R-3, order 3
```

### Required behavior

-   Link segments when evidence is sufficient.
-   Keep ambiguous candidates unlinked and route for review.
-   Support unlink/relink with audit history.
-   Reprocessing one segment must not corrupt other segments.
-   Recompute logical table view after a segment changes.
-   Preserve page-level and cell-level provenance.

## 5. Shifted or empty columns

Validation should compare: - Cell x-centers against inferred column
bands. - Header-to-cell alignment. - Column count and order. -
Neighboring row geometry. - Table grid lines and whitespace. - Expected
cell spans.

A blank cell is not inherently an anomaly. Flag a blank only when visual
evidence indicates content may have been missed.

## 6. Multi-level headers and merged cells

Represent header hierarchy and spans explicitly. Do not flatten a
grouped header into repeated labels unless a downstream export requires
it; preserve the original hierarchy and provide a derived flattened view
separately.

## 7. Timeline reconstruction

Store: - Time axis labels and scale. - Lane/activity labels. - Start/end
positions and inferred dates. - Milestones. - Dependencies/arrows. -
Legend and status encoding. - Source bbox and confidence.

If exact dates cannot be reliably derived from the visual scale,
preserve pixel/coordinate positions and mark dates uncertain.

## 8. Colored matrix reconstruction

Store raw color samples, normalized color values, legend items and
interpreted labels separately. Use tolerance ranges and account for
anti-aliasing. Avoid treating decorative colors as semantic without
evidence.

## 9. Chart and diagram extraction

Preserve chart title, axes, units, legends, labels, series and source
region. Distinguish values read from embedded text from values estimated
visually. Estimated values must be marked as estimates and must not
silently become exact numeric facts.

## 10. Acceptance criteria

-   Cross-page logical tables have ordered segment links.
-   Every row/cell can be traced to a source page and region.
-   Ambiguous continuation is not auto-merged.
-   Empty cells retain an explicit semantic state.
-   Merged headers and cells preserve spans.
-   Timeline and chart estimates are labeled.
-   Visual review can compare the reconstructed output with source
    regions.
