# 03 --- Intelligent Ingestion and Multimodal Extraction

## 1. Objective

Extract content from heterogeneous documents with page- and region-level
adaptive strategies. Preserve content, structure, visual semantics and
provenance.

## 2. Ingestion requirements

Validate: - Supported MIME type and file signature (do not trust
extension alone). - Maximum file size, page count and
decompressed/rendered size. - Corruption and encryption/password
status. - Malware scanning integration where required. - Checksum and
duplicate policy. - Tenant/owner authorization. - Safe filenames and
storage paths.

Keep original bytes immutable. Record checksum, file size, MIME, page
count, upload source and document version.

## 3. Document and page profiling

Profile document and each page: - Native text count and character
distribution. - Embedded image count and coverage. - Vector
path/line/rectangle density. - Page dimensions and rotation. - Text
block count and spatial distribution. - Likely columns, tables, figures
and regions. - Language and script where detectable. - Render quality
and OCR suitability.

Profiling should be cheap. Avoid full expensive vision inference solely
to classify every page unless benchmarking proves it worthwhile.

## 4. Adaptive routing

Use a strategy policy such as:

  -----------------------------------------------------------------------
  Page/region profile     Primary path            Escalation
  ----------------------- ----------------------- -----------------------
  Native text, simple     Native text + layout    OCR/vision for gaps
  flow                                            

  Scanned page            OCR + layout            Vision for ambiguous
                                                  regions

  Vector table            Geometry + table        Vision reconciliation
                          structure               

  Dense table             Table structure         High-resolution region
                          model/geometry          vision

  Timeline/Gantt          Geometry + visual       Vision + rule
                          interpretation          validation

  Colored matrix          Color segmentation +    Vision semantic
                          legend extraction       reconciliation

  Chart/diagram           Region detection +      Specialized chart
                          vision                  parser if useful

  Mixed content           Region-level routing    Combine and reconcile
  -----------------------------------------------------------------------

Routing must be configurable, measurable and versioned. Do not hard-code
one provider as the only path.

## 5. Rendering strategy

-   Render only pages/regions needed for visual processing.
-   Use adequate DPI based on smallest relevant text and model
    constraints.
-   Crop regions with padding; retain transform mapping to original page
    coordinates.
-   Avoid repeatedly rendering the same page.
-   Cache rendered page/region assets using a key derived from source
    checksum, page, render settings and renderer version.
-   Release large image buffers promptly.
-   Preserve page rotation and coordinate transforms.

## 6. Extraction adapter contract

Each adapter should accept a normalized request and return normalized
output: - Source document/page/region reference. - Extraction method and
provider/model version. - Content and structured elements. - Bounding
boxes and coordinate system. - Confidence or uncertainty information, if
supported. - Warnings and errors. - Token/cost/latency metadata where
available.

Provider-specific response formats must not leak into downstream
persistence or APIs.

## 7. Text and layout extraction

Preserve: - Reading order. - Paragraphs and headings. - Lists and
nesting. - Headers/footers/page numbers. - Columns and text blocks. -
Captions and footnotes. - Links and references where available. -
Bounding boxes.

Do not flatten all page text into one string before layout analysis.

## 8. Table extraction

Identify table regions, boundaries, rows, columns, cells, header
hierarchy, merged cells, row/column spans, cell text and cell geometry.
Represent genuinely blank cells explicitly. Keep uncertain cell
assignments flagged.

Do not infer a cell value from neighboring rows or columns. Maintain raw
extraction and normalized reconstruction separately.

## 9. Charts, timelines and matrices

For charts: - Detect chart region, title, axes, units, legend, labels
and data series where recoverable. - Preserve uncertainty; do not
fabricate precise values from pixels.

For timelines: - Identify lanes, activities, time scale, bars,
milestones, dependencies and legend. - Map graphical positions to dates
only when scale and labels support the mapping. - Preserve original
geometry.

For colored matrices: - Extract row/column labels and legend. - Sample
cell color using a documented method. - Account for anti-aliasing,
transparency, borders and compression. - Store raw color and interpreted
category separately. - Validate category mapping against the legend.

## 10. Cross-page extraction

Pass candidate table continuation context to the next-page stage. Do not
merge tables solely because they look similar. Require evidence such as
repeated column geometry, compatible headers, continuation labels, row
sequence or explicit document cues.

Store a logical table ID and ordered page segments. Preserve each
segment's own page and region provenance.

## 11. Normalization

Normalize dates, numbers, units and whitespace only in a separate
normalized field. Preserve raw text. Record locale, unit conversion and
normalization rules. Never discard the original representation.

## 12. Extraction acceptance criteria

-   No page silently skipped.
-   Every output item links to a source page and region where possible.
-   Strategy and model version recorded.
-   Raw and normalized outputs retained.
-   Empty cells distinguished from missing extraction.
-   Low-confidence or conflicting output flagged.
-   Region crops map back to original page coordinates.
-   Reprocessing does not duplicate persisted results.
