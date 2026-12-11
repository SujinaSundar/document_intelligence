# Autonomous Email-to-Answer PDF Intelligence Subsystem

General-purpose, security-gated email + PDF intelligence pipeline built with Python 3.12 (`uv`), PostgreSQL 16 (`pgvector` + `tsvector` + `pg_trgm`), ClamAV (`clamd`), PyMuPDF, RapidOCR/OpenCV (or Azure Document Intelligence), local `BAAI/bge-base-en-v1.5` + `BAAI/bge-reranker-base`, deterministic AST `Decimal` math verification, FastAPI, and Typer CLI.

---

## Architecture Highlights

- **Intake & Thread Resolution (R01):** Splits multi-`.eml` and inline-quoted reply chains chronologically in normalized UTC, tracks per-message PDF attachments (`threads` + `sources.attached_by_message_id`), and resolves active vs. superseded directives and ambiguities once per thread (`email_messages.parsed_directives_json`).
- **Fail-Closed Malware Gate (R02):** Streams every attachment over TCP to `clamd` (`INSTREAM` on port `3310`) before PyMuPDF opens it, logs `scan_receipts`, quarantines infected payloads, and fails closed if ClamAV is unreachable.
- **3-Stage PDF Extraction & Completeness (R03):** Profiles `1..N` physical pages into `page_manifest`, routes upright native pages to PyMuPDF and scanned/rotated/tabular/hybrid pages to 300-DPI deskewed Azure Layout or local CPU RapidOCR + OpenCV table reconstruction, validates ink-vs-bbox coverage and table integrity, and escalates incomplete/chart regions to Vision LLM (`max_retries=1`).
- **Token-Safe Chunking & Hybrid Indexing (R04–R05):** Uses `BAAI/bge-base-en-v1.5`'s tokenizer (`<= 420` tokens/chunk), preserves atomic tables in `structured_tables` with header-repeating row-group sub-chunks, enforces `index_metadata` lock (`768`-dim), and combines dense cosine (`pgvector` HNSW), `tsvector`, `pg_trgm`, and exact identifier/currency/contact lookup via RRF + `BAAI/bge-reranker-base`.
- **AST Math & Deterministic Verifier (R06–R07):** Executes `CalculationPlan` via restricted Python AST `decimal.Decimal` evaluation (with unit checks), verifies DB chunk existence, verbatim fidelity, constraints/entity/period/sign alignment without per-answer AI verification calls, and returns `UNSUPPORTED` when evidence is missing or conflicting.

---

## Setup (Windows + `uv` + Docker)

1. **Install dependencies:**
   ```powershell
   uv sync
   ```
2. **Start PostgreSQL (`pgvector`) and ClamAV (`clamd`):**
   ```powershell
   docker compose up -d
   docker compose ps
   ```
   Wait until both `email_intel_postgres` (host port `55432`) and `email_intel_clamav` (port `3310`) report `(healthy)`.
3. **Configure environment (optional for cloud APIs; local-only works out of the box):**
   Copy `.env.example` to `.env`.
   - For **100% local / air-gapped mode**, set:
     ```env
     LOCAL_ONLY=true
     OLLAMA_BASE_URL=http://localhost:11434
     OLLAMA_VISION_MODEL=qwen2.5vl:7b
     ```
   - For cloud primary + local fallback, set `GEMINI_API_KEY`, `AZURE_DOC_INTEL_ENDPOINT`, and `AZURE_DOC_INTEL_KEY` with `LOCAL_ONLY=false`.

---

## Running the Live Web UI (`http://localhost:8006`)

```powershell
uv run --no-sync uvicorn src.api:app --host 0.0.0.0 --port 8006
# or:
uv run --no-sync python -m src.api
```

Open `http://localhost:8006` in your browser for the 4-tab Presentation UI:
1. **Ingest & Profile** (`.eml` drag-and-drop upload, ClamAV receipts, `PageProfiler`/`ExtractionRouter`, `ai_call_logs` telemetry)
2. **Email Thread & Directives** (UTC chronological messages, active/superseded rules, ambiguities, extracted questions)
3. **Storage & Readback** (filterable `page_manifest` + live `Verify Readback` button)
4. **Ask & Verified Answers** (`Answer All Email Questions` + live ad-hoc box + AST `Decimal` trace + `AnswerVerifier` checklist + evidence)

---

## CLI Commands (`src/cli.py`)

```powershell
# 1. Ingest one or more .eml files into a thread
uv run --no-sync python -m src.cli ingest tests/fixtures/unseen_procurement_thread.eml

# 2. Batch-answer all extracted email questions and export answers.json
uv run --no-sync python -m src.cli answer-email <THREAD_ID> --out answers.json

# 3. Ask an ad-hoc question
uv run --no-sync python -m src.cli ask <THREAD_ID> "What is the approved price for SKU-710?"

# 4. Verify disk SHA-256 + page_manifest + chunk-ID parity (e.g., after DB restart)
uv run --no-sync python -m src.cli verify-readback <THREAD_ID>

# 5. Run Section 7 benchmark & reranker ablation report
uv run --no-sync python -m src.cli evaluate
```

---

## Running the Test Suite

```powershell
uv run --no-sync pytest
```
