# Operations & Security Runbook

## 1. Service Startup & Readiness Checks
1. **Start infrastructure (`PostgreSQL 16 + pgvector`, `ClamAV`):**
   ```powershell
   docker compose up -d
   ```
2. **Start API Server (with embedded background job worker on port `8006`):**
   ```powershell
   uv run --no-sync uvicorn src.api:app --host 0.0.0.0 --port 8006
   ```
   Or run standalone worker process (`ENABLE_EMBEDDED_WORKER=false` on API nodes):
   ```powershell
   uv run --no-sync python -m src.worker
   ```
3. **Readiness Probe (`GET /healthz`):**
   - Returns `200 {"status": "ok", "postgres": true, "clamav": true, ...}` when both PostgreSQL and ClamAV `PING` succeed; returns `503` if either fails.

## 2. Production Security Configuration
Set in `.env` (never commit `.env`):
- `API_AUTH_ENABLED=true`
- `API_KEY=<32+ char cryptographically random secret>` (clients pass `X-API-Key: <key>` or `Authorization: Bearer <key>`)
- `LOG_FORMAT_JSON=true` (emits single-line JSON logs with `request_id` matching `X-Request-ID`)
- `MAX_UPLOAD_BYTES=104857600` (`100 MiB` upload + ClamAV cap)
- `MAX_PDF_PAGES=1000` (intake DoS guardrail)
- `ENABLE_PROMPT_INJECTION_DELIMITERS=true` (isolates untrusted document/email context)

## 3. Database Migrations & Rollbacks
- Forward migrations in [src/db/migrations/](file:///d:/Sujina_Work/email_to_answer/src/db/migrations) apply automatically in lexical order on `apply_schema()` and are tracked in `schema_migrations`.
- Reversible down scripts live in [src/db/migrations/down/](file:///d:/Sujina_Work/email_to_answer/src/db/migrations/down). Before running a down script:
  1. Take a PostgreSQL logical dump:
     ```powershell
     docker exec email_intel_postgres pg_dump -U postgres -d email_intel > backup_before_rollback.sql
     ```
  2. Stop active API/worker processes, apply the targeted `down/<NNN>_*.sql`, and delete the rolled-back version row from `schema_migrations`.

## 4. Extraction Versioning Rollback & Stuck Jobs
- **Page Extraction Rollback:** Inspect versions via `GET /api/v1/sources/{source_id}/pages/{page_num}/versions` and restore a previous run non-destructively via `POST /api/v1/sources/{source_id}/pages/{page_num}/rollback` (`{"run_id": "..."}`).
- **Job Recovery & Diagnostics:**
  - Query active/failed jobs via `GET /api/v1/jobs` or `uv run --no-sync python -m src.cli job-status <job_id>`.
  - Expired worker leases (`lease_expires_at < NOW()`) are automatically reclaimed on next worker poll without losing per-page checkpoints (`job_page_checkpoints`).
  - Requeue failed or cancelled jobs with `POST /api/v1/jobs/{job_id}/retry`.
- **ClamAV Fail-Closed Incident (`503`):** Check `docker logs email_intel_clamav` and confirm `clamd` port `3310` is healthy (`PING` -> `PONG`). Never disable malware scanning during outages.
