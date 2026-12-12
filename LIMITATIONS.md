# System Limitations & Production Hardening Gaps

1. **PDF-Only Attachment Scope:**
   - The intake pipeline intentionally extracts and processes `.pdf` (`application/pdf`) attachments only; `.docx`, `.xlsx`, `.csv`, and standalone image attachments are skipped.

2. **Free-Tier API Quotas & Local CPU Latency:**
   - **Layout OCR (Azure F0 vs. Local Docling):** Azure Document Intelligence `F0` is capped at 500 free pages/month and rate-limited (`429`). When Azure keys are unset, exhausted, or `LOCAL_ONLY=true`, the router automatically runs **local Docling (`TableFormer` + `RapidOCR`)** on CPU at `$0`. On large scanned or vector-outlined PDFs (hundreds of pages with no selectable text), the first uncached CPU OCR pass can take tens of minutes, while cached re-runs finish in under a minute via fingerprinted SHA-256 page caching.
   - **Local CPU Embedding & Reranking:** First-run initialization downloads local weights (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`) once. Embedding thousands of chunks (`<= 420` tokens each) on CPU adds noticeable one-time ingestion latency (production can accelerate this 3–5× using ONNX/INT8 quantization or GPU). At query time, local cross-encoder reranking adds ~0.6s of CPU latency on top of ~0.18s hybrid RRF retrieval.
   - **Gemini AI Studio Free Tier (`gemini-2.5-flash`):** Subject to RPM/TPM caps; `LOCAL_ONLY=true` routes Vision/LLM steps to local Ollama (`qwen2.5vl:7b`) or deterministic extractive fallback.

3. **Extraction Completeness, Synthesis & Large-PDF Ingestion:**
   - **Visual Pages & `needs_review` Sensitivity:** Dense charts, cover artwork, shaded banners, and low-confidence tables (`conf < 0.85`) escalate to a Vision LLM (`max_retries=1`). When Vision calls are unavailable, rate-limited, or remain below threshold, Layout OCR's extracted text and tables are still preserved and indexed, while those pages are transparently flagged `needs_review` in `page_manifest` rather than silently marked `completed`.
   - **Offline Synthesis Fallback:** When external and local LLM providers are offline or unconfigured, `QAPipeline` falls back to deterministic extractive synthesis (accurate for direct verbatim lookups and `UNSUPPORTED` negative-control abstention, while dynamic multi-step `CalculationPlan` generation requires an active LLM or caller-supplied plan).
   - **Synchronous Ingestion vs. Background Queue:** Because full ingestion commits in a single ACID transaction, very large multi-hundred-page PDFs are best pre-ingested via CLI (`src.cli ingest`) rather than a synchronous browser HTTP upload. Production deployments should move ingestion to an async background worker queue (e.g., Celery/Redis) with live progress polling.

4. **Security & Production Hardening Gaps:**
   - FastAPI serves without built-in authentication, RBAC, TLS termination, or per-tenant isolation; a production deployment should place it behind an authenticated API gateway with TLS and tenant-scoped row-level security.
   - `docker-compose.yml` uses local development database credentials (`postgres`/`postgres` on host port `55432`) and binds ClamAV on `3310` without network TLS (with `StreamMaxLength` and socket timeouts raised for large PDF attachments). Production deployments require secret rotation, private container networking, and policy-aligned attachment size limits.