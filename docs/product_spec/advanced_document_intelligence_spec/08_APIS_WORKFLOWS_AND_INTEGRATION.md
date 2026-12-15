# 08 --- API, Workflow and Integration Contracts

## 1. Objective

Expose stable APIs and durable workflows for document upload,
processing, status, extraction retrieval, review and downstream
indexing.

Antigravity must first inspect existing routes and preserve
compatibility where possible.

## 2. Core API capabilities

Suggested logical endpoints (adapt naming and versioning to existing
conventions):

  Capability              Example
  ----------------------- --------------------------------------------------
  Upload                  `POST /api/v1/documents`
  List/get document       `GET /api/v1/documents/{document_id}`
  Start processing        `POST /api/v1/documents/{document_id}/process`
  Job status              `GET /api/v1/jobs/{job_id}`
  Cancel job              `POST /api/v1/jobs/{job_id}/cancel`
  Page results            `GET /api/v1/documents/{id}/pages/{page_number}`
  Tables                  `GET /api/v1/documents/{id}/tables`
  Logical table           `GET /api/v1/tables/{logical_table_id}`
  Validation findings     `GET /api/v1/jobs/{job_id}/findings`
  Reprocess region/page   `POST /api/v1/jobs/{job_id}/reprocess`
  Review task             `GET /api/v1/review-tasks/{task_id}`
  Approve/correct         `POST /api/v1/review-tasks/{task_id}/actions`

Do not expose internal storage paths, secrets or provider credentials.

## 3. Processing job state machine

Suggested states:
`QUEUED -> PROFILING -> EXTRACTING -> RECONSTRUCTING -> VALIDATING -> REVIEW_REQUIRED or PERSISTING -> INDEXING -> COMPLETED`

Failure/cancellation states: `RETRY_WAIT`, `FAILED`, `CANCEL_REQUESTED`,
`CANCELLED`, `PARTIALLY_COMPLETED`.

Define allowed transitions and terminal states. Store stage-level status
and timestamps. A job should not report `COMPLETED` until required
persistence and configured indexing steps are complete.

## 4. Job contract

Return: - `job_id` - `document_id` - `document_version_id` - `status` -
`created_at` - `status_url` - optional estimated completion only if a
reliable estimate exists

Use `202 Accepted` for asynchronous processing.

## 5. Idempotency

Accept an idempotency key for upload/process requests where appropriate.
Repeated requests with the same key and same payload should return the
original operation. Conflicting payloads must return a clear conflict
response.

## 6. Errors

Use stable error codes and safe messages: - `UNSUPPORTED_FILE_TYPE` -
`FILE_TOO_LARGE` - `DOCUMENT_CORRUPT` - `PASSWORD_REQUIRED` -
`RATE_LIMITED` - `PROVIDER_UNAVAILABLE` - `EXTRACTION_FAILED` -
`VALIDATION_FAILED` - `JOB_NOT_CANCELLABLE` - `RESOURCE_LIMIT_EXCEEDED`

Include trace/correlation ID. Do not expose stack traces or
secret/provider internals to clients.

## 7. Events and integrations

If events are used, define versioned schemas for: - DocumentUploaded. -
ProcessingStarted. - PageProfiled. - ExtractionCompleted. -
ValidationFindingCreated. - ReviewRequired. - DocumentApproved. -
IndexingCompleted. - ProcessingFailed.

Events must carry stable IDs and source version references. Consumers
must be idempotent.

## 8. RAG/search integration

Only index approved or explicitly eligible extraction versions. Each
chunk must retain: - document ID/version. - page number(s). -
region/table/cell reference where applicable. - extraction version. -
source URI or authorized source locator. - content type and heading
context. - validation status.

For tables, preserve row/column headers and relationships. Do not
flatten complex tables into disconnected text fragments without a
structured representation. Retrieval answers should cite source page and
relevant table/region.

## 9. API acceptance criteria

-   OpenAPI documentation is current.
-   Long jobs are asynchronous.
-   Job status is durable and accurate.
-   Retries and duplicate requests are safe.
-   Errors are structured.
-   Existing clients remain compatible or receive a migration path.
-   RAG results retain source provenance.
