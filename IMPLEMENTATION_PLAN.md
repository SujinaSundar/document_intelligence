# IMPLEMENTATION_PLAN.md — Autonomous Email-to-Answer Intelligence Subsystem

**Target Environment:** Windows + Antigravity IDE + Python 3.11+ (`uv`) + Docker Desktop (`pgvector/pgvector:pg16`, `clamav/clamav:stable`)  
**Timeline:** 3 focused days (+ 1-day buffer) for working end-to-end prototype + presentation UI  
**Scope:** General-purpose, PDF-only attachment intelligence subsystem aligned with `Requirements.pdf` (R01–R07, A01–A05, Sections 7–8) and all 10 Manager Sign-Off Conditions.

---

## 1. Non-Negotiable Architectural Rules (Read Before Every Step)

1. **General-Purpose Only (Manager #1):** Zero document-specific rules, manual page numbers, hardcoded table schemas, predefined answers, or question-specific formulas. Any supplied financial ticket is strictly a validation test case; the exact same code and prompts must run on unseen manager-provided tickets with zero modifications.
2. **Independent Workflows (Manager #2):** Complete PDF extraction, storage, and indexing must finish independently of any questions. Reuse stored knowledge for all subsequent questions without re-extracting.
3. **Deterministic-First Verification (Manager #3):** `AnswerVerifier` must rely on deterministic Python checks by default (chunk existence, verbatim value fidelity, entity/period/unit/sign checks, AST `Decimal` math verification). Do **not** add a separate AI verification call for every answer, and never reject or strip valid evidence-backed answers without a logged deterministic justification.
4. **Deep Extraction Completeness (Manager #4):** Do **not** rely solely on a `< 10 characters` threshold. Detect:
   - **Partially extracted pages** (compare bounding-box area of extracted text/tables against visible non-white ink area on the 300-DPI render).
   - **Mixed native + scanned pages** (even when `native_text_chars >= 50`, run OCR/layout on embedded raster regions when `embedded_image_area_ratio > 0.15` or uncovered ink remains).
   - **Missing table cells** (validate consistent row/column counts and unexpected empty-cell ratios).
5. **BGE Token Safety, Index Isolation & Exact Lookup (Manager #5):**
   - Tokenize with `BAAI/bge-base-en-v1.5`'s actual tokenizer (`<= 420` tokens/chunk, ~50-token overlap for prose) so long tables and sections are never silently truncated by the 512-token limit.
   - Store full atomic tables in `structured_tables` (`parent_table_id`), and index long tables as **header-repeating row-group sub-chunks** linked to `parent_table_id`.
   - Enforce an `index_metadata` table lock (`embedding_model`, `embedding_dim`) so incompatible embedding models can never be mixed in the same `pgvector` index.
   - Preserve exact lookup (`tsvector` + `pg_trgm` + normalized numeric/identifier/contact matching) alongside dense vector search, Reciprocal Rank Fusion (RRF), and local `BAAI/bge-reranker-base`.
6. **AI-Call Telemetry & Optimization (Manager #6):** Log every AI call (`stage`, `provider`, `model`, `call_count`, `input_tokens`, `output_tokens`, `latency_ms`, `estimated_cost_usd`) to `ai_call_logs`. Never generate AI chunk descriptions, avoid repeated thread reasoning, and cap retries (`max_retries=1`; zero unbounded verification loops).
7. **Operational Malware Gate & Privacy (R02, A02, Manager #9):** Scan every attachment through local ClamAV (`clamd`) *before* PyMuPDF touches it, log `scan_receipts`, and quarantine threats. Support `LOCAL_ONLY=true` (local Docling + local Ollama `qwen2.5vl:7b`) so confidential data never leaves the local machine.
8. **Benchmarking & Full Deliverables (Manager #7, #8, #10):** Measure actual stage-by-stage performance, apply safe speedups (parallel rendering, SHA-256 content-hash caching, batched CPU embeddings), and deliver runnable code, `README.md`, working CLI + Presentation UI, `evaluate.py` accuracy/precision/recall/F1 results, evidence-backed answers, processing statistics, and `LIMITATIONS.md`.

---

## 2. Tech Stack, Cost & Fallback Configuration

| Layer | Primary (`$0` Dev/Demo) | Offline / Quota Fallback (`LOCAL_ONLY=true`) |
| :--- | :--- | :--- |
| **Runtime & API** | Python 3.11+, `uv`, FastAPI, Typer CLI | Same |
| **Database & Search** | Docker `pgvector/pgvector:pg16` (`vector(768)` HNSW + `tsvector` GIN + `pg_trgm`) | Same |
| **Malware Scanner** | Docker `clamav/clamav:stable` (`clamd` TCP port 3310) | Same (fail-closed) |
| **PDF Profiler & Native** | PyMuPDF (`fitz`) + Pillow/OpenCV deskew | Same |
| **Layout & Table OCR** | Azure Document Intelligence `F0` (`prebuilt-layout`, 500 free pages/mo) | Local **Docling** (`TableFormer` + `RapidOCR`, CPU) |
| **Vision & Thread/Plan LLM** | Gemini AI Studio Free Tier (`gemini-2.5-flash`) | Groq/OpenRouter Free Tier or local **Ollama** (`qwen2.5vl:7b`) |
| **Embeddings & Reranker** | Local CPU `BAAI/bge-base-en-v1.5` (768-dim) + `BAAI/bge-reranker-base` | Same (100% local, `$0`) |
| **Presentation UI** | Single-page HTML/Tailwind/JS served directly by FastAPI at `GET /` | Same |

---

## 3. Target Repository Structure

```text
email_to_answer/
├── PROJECT_RULES.md            # Permanent Antigravity guardrails
├── IMPLEMENTATION_PLAN.md      # This master blueprint
├── README.md                   # Setup, Docker, .env, CLI & UI runbook
├── LIMITATIONS.md              # Free-tier limits, CPU latency, PDF-only scope
├── docker-compose.yml          # PostgreSQL 16 (pgvector) + ClamAV (clamd)
├── pyproject.toml              # uv-managed dependencies
├── .env.example                # API keys, LOCAL_ONLY, thresholds
├── src/
│   ├── config.py               # Pydantic settings, thresholds, fallback toggles
│   ├── telemetry.py            # AI call + stage latency/token/cost logger
│   ├── db/
│   │   ├── schema.sql          # Complete PostgreSQL schema + index_metadata lock
│   │   └── repository.py       # ACID persistence, SHA-256 & chunk-ID census
│   ├── intake/
│   │   ├── email_parser.py     # R01: RFC .eml thread splitter + PDF extractor
│   │   └── malware_scanner.py  # R02: ClamAV clamd INSTREAM + quarantine + receipt
│   ├── extraction/
│   │   ├── page_profiler.py    # R03: PyMuPDF signals + orientation + mixed-page flags
│   │   ├── completeness.py     # Uncovered-ink bbox ratio + table integrity validator
│   │   ├── router.py           # R03: 3-stage autonomous tool router + hash cache
│   │   └── extractors/
│   │       ├── pymupdf_ext.py
│   │       ├── azure_layout.py
│   │       ├── docling_ext.py
│   │       └── vision_llm.py
│   ├── indexing/
│   │   ├── chunker.py          # R04: bge tokenizer (<=420 tok), atomic tables + row-groups
│   │   └── embedder.py         # R05: batched local BAAI/bge-base-en-v1.5 + lock check
│   ├── qa/
│   │   ├── thread_resolver.py  # UTC directives, superseded rules, ambiguities, questions
│   │   ├── retriever.py        # Hybrid RRF + exact lookup + bge-reranker + parent table/footnote
│   │   ├── calculator.py       # Restricted Python AST decimal.Decimal + unit check
│   │   └── verifier.py         # R06-R07: deterministic AnswerVerifier + UNSUPPORTED
│   ├── ui/
│   │   └── index.html          # FastAPI-served Presentation UI
│   ├── api.py                  # FastAPI REST endpoints + static UI serving
│   ├── cli.py                  # ingest, answer-email, ask, verify-readback, evaluate
│   └── evaluate.py             # Section 7 accuracy, precision, recall, F1 & benchmarks
└── tests/
    ├── test_step1_intake_profile.py
    ├── test_step2_extraction.py
    ├── test_step3_indexing_readback.py
    ├── test_step4_qa_verifier.py
    └── fixtures/               # Synthetic ops/procurement .eml + mixed PDF + EICAR
```

---

## 4. Database Schema (`src/db/schema.sql`)

- **`index_metadata`**: `id (PK, single row)`, `embedding_model TEXT NOT NULL`, `embedding_dim INT NOT NULL`, `created_at TIMESTAMPTZ` — hard lock preventing mixed embedding spaces.
- **`threads`**: `thread_id UUID PK`, `thread_key TEXT UNIQUE NOT NULL`, `subject`, `created_at TIMESTAMPTZ` — groups multi-`.eml` conversations into a single chronological thread.
- **`sources`**: `source_id UUID PK`, `thread_id UUID NULL FK`, `attached_by_message_id UUID NULL FK`, `attached_by_rfc_message_id`, `email_filename`, `subject`, `attachment_filename`, `raw_bytes_path`, `sha256 TEXT NOT NULL`, `byte_size BIGINT`, `physical_page_count INT`, `status TEXT`, `created_at`.
- **`scan_receipts`**: `receipt_id UUID PK`, `source_id FK`, `engine_version`, `verdict TEXT` (`CLEAN` | `INFECTED` | `ERROR`), `signature TEXT`, `quarantine_path TEXT`, `scanned_at`.
- **`email_messages`**: `message_id UUID PK`, `thread_id UUID NULL FK`, `source_id UUID NULL FK`, `rfc_message_id`, `in_reply_to`, `references_json JSONB`, `sender`, `recipients JSONB`, `subject`, `sent_at_utc TIMESTAMPTZ`, `sequence_num INT`, `body_text`, `content_hash`, `parsed_directives_json JSONB`.
- **`page_manifest`**: `source_id FK`, `physical_page_num INT`, `page_type TEXT` (`digital` | `scanned` | `vector_outlined` | `hybrid`), `native_text_chars INT`, `vector_drawing_count INT`, `embedded_image_area_ratio FLOAT`, `text_column_count INT`, `orientation_angle INT`, `mixed_native_image BOOLEAN`, `selected_tool TEXT`, `escalated_to_vlm BOOLEAN`, `ink_coverage_ratio FLOAT`, `extracted_bbox_coverage FLOAT`, `confidence FLOAT`, `status TEXT` (`pending` | `completed` | `partially_completed` | `escalated` | `failed` | `needs_review`), `PRIMARY KEY (source_id, physical_page_num)`.
- **`extracted_units`**: `unit_id UUID PK`, `source_id FK`, `physical_page_num INT`, `unit_type TEXT` (`text` | `heading` | `footnote` | `figure` | `chart`), `heading_path TEXT`, `content_text TEXT`, `structured_json JSONB`, `bbox_json JSONB`, `confidence FLOAT`, `extractor TEXT`.
- **`structured_tables`**: `table_id UUID PK`, `source_id FK`, `physical_page_num INT`, `table_title TEXT`, `flattened_headers JSONB`, `rows_json JSONB`, `markdown_text TEXT`, `detected_unit TEXT`, `footnote_unit_ids JSONB`, `row_count INT`, `col_count INT`, `integrity_status TEXT`.
- **`chunks`**: `chunk_id UUID PK`, `thread_id UUID NULL FK`, `source_id UUID NULL FK`, `physical_page_num INT`, `chunk_type TEXT` (`prose` | `table_row_group` | `figure` | `email_message`), `parent_table_id UUID NULL`, `token_count INT` (`<= 420`), `content_text TEXT`, `tsv TSVECTOR` (GIN indexed), `embedding VECTOR(768)` (HNSW indexed), `metadata_json JSONB`.
- **`answers`**: `answer_id UUID PK`, `thread_id UUID NULL FK`, `source_id UUID NULL FK`, `question_text TEXT`, `origin TEXT` (`email_extracted` | `ad_hoc`), `status TEXT` (`VERIFIED` | `UNSUPPORTED`), `answer_text TEXT`, `reported_values_json JSONB`, `calculation_plan_json JSONB`, `calculated_result_json JSONB`, `cited_chunk_ids JSONB`, `verifier_checks_json JSONB`, `created_at`.
- **`ai_call_logs`**: `log_id UUID PK`, `source_id UUID NULL`, `stage TEXT`, `provider TEXT`, `model TEXT`, `call_count INT`, `input_tokens INT`, `output_tokens INT`, `latency_ms INT`, `estimated_cost_usd NUMERIC(10,6)`, `created_at`.

---

## 5. Five-Step Execution Plan for Antigravity

### Step 1 — Foundation, Intake, Security & PDF Profiling (Day 1 AM)
- **Build:** `pyproject.toml` (`uv`), `docker-compose.yml` (persistent Postgres volume + ClamAV), `src/db/schema.sql`, `src/config.py`, `src/telemetry.py`, `src/intake/email_parser.py` (R01), `src/intake/malware_scanner.py` (R02), `src/extraction/page_profiler.py` (R03).
- **Details:**
  - `email_parser.py` splits arbitrary `.eml` reply chains chronologically by normalized UTC timestamp using RFC headers (`Message-ID`, `In-Reply-To`, `References`, `Date`) and quote delimiters, extracting PDF attachments + SHA-256.
  - `malware_scanner.py` streams attachment bytes to `clamd` TCP port 3310 (`INSTREAM`), logs `scan_receipts`, quarantines infected payloads, and fails closed if ClamAV is unreachable.
  - `page_profiler.py` measures per-page `native_text_chars`, `vector_drawing_count`, `embedded_image_area_ratio`, text-block columns, and thumbnail orientation angle; flags mixed native + embedded image pages; pre-commits all `1..N` rows into `page_manifest`.
- **Done Criteria:** `docker compose up -d` healthy; `schema.sql` applies cleanly; `pytest tests/test_step1_intake_profile.py` passes (RFC thread split, ClamAV clean + EICAR quarantine, synthetic digital/scanned/vector/hybrid PDFs).

### Step 2 — Autonomous 3-Stage Extraction, Completeness & Telemetry (Day 1 PM)
- **Build:** `src/extraction/router.py`, `src/extraction/completeness.py`, `src/extraction/extractors/{pymupdf_ext.py, azure_layout.py, docling_ext.py, vision_llm.py}`.
- **Details:**
  - **Stage 1 (Profile):** Read `page_manifest` signals.
  - **Stage 2 (Primary Route):** Upright clean native pages (`native_text_chars >= 50`, low grid/image ratio) → `pymupdf_ext.py`; scanned, vector-outlined, rotated, or tabular pages → parallel 300-DPI PNG render + auto-deskew → `azure_layout.py` (or `docling_ext.py` on quota/outage/`LOCAL_ONLY=true`). Mixed native+image pages also OCR embedded image regions.
  - **Stage 3 (Completeness & Escalation):** `completeness.py` checks (a) uncovered non-white ink area vs. extracted text/table bounding boxes, (b) `< 10 chars` with `> 1.5%` ink, (c) table column-count/empty-cell anomalies, and (d) `conf < 0.85` or `figure/chart` regions → automatically escalates to `vision_llm.py` (Gemini or Ollama `qwen2.5vl:7b`) with strict Pydantic schema, `finish_reason != "length"`, and `max_retries=1`.
  - **Caching & Telemetry:** Cache per-page extraction using extractor-specific keys (`PDF SHA-256 + page_num + config` for PyMuPDF; `SHA-256(page_png_bytes) + config/model/prompt/schema` for Azure Layout, Docling, and Vision LLM), keeping completeness thresholds outside the cache; log every call/token/latency/cost to `ai_call_logs`.
- **Done Criteria:** `pytest tests/test_step2_extraction.py` passes on synthetic mixed/rotated/table/chart/partial-OCR PDFs; zero silent drops; `page_manifest` records explicit status per page.

### Step 3 — Token-Safe Chunking, Storage & Hybrid Indexing (Day 2 AM)
- **Build:** `src/indexing/chunker.py`, `src/indexing/embedder.py`, `src/db/repository.py`.
- **Details:**
  - `chunker.py` uses `BAAI/bge-base-en-v1.5`'s actual tokenizer (`<= 420` tokens/chunk). Splits prose by heading hierarchy; stores full tables atomically in `structured_tables` and indexes long tables as **header-repeating row-group sub-chunks** referencing `parent_table_id`. Zero AI-generated chunk descriptions.
  - `embedder.py` checks `index_metadata` lock (`BAAI/bge-base-en-v1.5`, `768`) before writing vectors, runs batched local CPU inference (`fastembed` / `sentence-transformers`), and populates `chunks.embedding` + `chunks.tsv` + `pg_trgm` indexes.
  - `repository.py` implements `verify_readback(source_id)`: verifies file SHA-256 on disk, `COUNT(page_manifest) == physical_page_count`, and `set(stored_chunk_ids) == set(indexed_chunk_ids)`.
- **Done Criteria:** `pytest tests/test_step3_indexing_readback.py` passes including `docker compose restart postgres` followed by `verify_readback` (`100%` parity, `max(token_count) <= 420`).

### Step 4 — Generic Thread Resolver, Hybrid Retrieval, AST Math & Verifier (Day 2 PM)
- **Build:** `src/qa/thread_resolver.py`, `src/qa/retriever.py`, `src/qa/calculator.py`, `src/qa/verifier.py`.
- **Details:**
  - `thread_resolver.py` runs once per ingested email thread (cached in `email_messages.parsed_directives_json`), extracting `active_constraints`, `superseded_instructions`, `thread_facts`, `ambiguities`, and `extracted_questions`.
  - `retriever.py` runs hybrid dense (`pgvector` HNSW) + lexical (`tsvector` + `pg_trgm` + exact numeric/identifier/contact match) merged via RRF, filtered by active constraints, reranked by local `BAAI/bge-reranker-base`, and expanded with full parent tables (`structured_tables`) and linked footnotes.
  - `calculator.py` executes structured `CalculationPlan` expressions via a restricted Python AST evaluator (`decimal.Decimal`, whitelisted arithmetic ops only, unit compatibility check), keeping `reported` vs. `calculated` values separate.
  - `verifier.py` runs **deterministic Python checks only** by default (chunk existence in DB, verbatim value match, entity/period/unit/sign alignment, AST recomputation). Never rejects a valid evidence-backed answer without a specific logged deterministic failure; returns explicit `UNSUPPORTED` when evidence is missing or conflicting. Persists results in `answers`.
- **Done Criteria:** `pytest tests/test_step4_qa_verifier.py` passes on directive overrides, AST calculations, valid-answer preservation, and missing-evidence `UNSUPPORTED` controls.

### Step 5 — FastAPI, Presentation UI, Evaluation & Benchmarks (Day 3 + Buffer)
- **Build:** `src/api.py`, `src/ui/index.html`, `src/cli.py`, `src/evaluate.py`, `README.md`, `LIMITATIONS.md`, synthetic unseen operations/procurement `.eml` + mixed PDF fixture.
- **FastAPI Endpoints:**
  - `GET /` — serves `src/ui/index.html`
  - `POST /api/ingest` — multipart `.eml` upload → runs R01–R05 + `thread_resolver`
  - `GET /api/sources/{source_id}/status` — ClamAV receipt, `PageProfiler` & `ExtractionRouter` counts, `page_manifest` table, chunk parity
  - `GET /api/sources/{source_id}/thread` — chronological messages, active/superseded directives, ambiguities, extracted questions
  - `POST /api/sources/{source_id}/answer-all` — batch-answers all extracted email questions and persists to `answers`
  - `POST /api/ask` — answers any live ad-hoc question via `retriever` → `calculator` → `verifier`
  - `POST /api/sources/{source_id}/verify-readback` — live post-restart SHA-256 + chunk-ID parity check
  - `GET /api/sources/{source_id}/telemetry` — stage-by-stage timing, AI call count, tokens, and cost from `ai_call_logs`
- **Presentation UI (`src/ui/index.html`):**
  - 4 tabs: (1) Ingest & Profile (drag-and-drop `.eml` + ClamAV + PageProfiler/Router + Telemetry), (2) Email Thread & Directives, (3) Storage & Post-Restart Readback, (4) Ask & Verified Answers (**"Answer All Email Questions"** batch list + live ad-hoc question box + AST math trace + Evidence & `AnswerVerifier` checklist).
- **Done Criteria:** End-to-end UI + CLI demo passes on both the supplied financial ticket and the unseen synthetic operations/procurement ticket with zero code changes; `evaluate.py` outputs extraction completeness, retrieval precision/recall/F1, exact-field accuracy, A01–A05 pass receipts, and stage-by-stage processing benchmarks.

---

## 6. Final Deliverables Checklist (Manager Condition #10)

- [ ] Runnable source code + `README.md` (`uv` + `docker compose up` + `LOCAL_ONLY=true` guide)
- [ ] Live end-to-end demonstration (CLI + FastAPI Web UI accepting arbitrary `.eml` uploads)
- [ ] Extraction completeness, retrieval precision/recall/F1, and exact-field accuracy report (`evaluate.py`)
- [ ] Evidence-backed answers (`answers.json` + UI) with `reported` vs. `calculated` AST traces and `UNSUPPORTED` negative controls
- [ ] Stage-by-stage processing statistics (actual runtime, AI call counts, tokens, cost from `ai_call_logs`, and speedup notes)
- [ ] `LIMITATIONS.md` (free-tier quotas, CPU fallback latency, PDF-only scope, production hardening gaps)
