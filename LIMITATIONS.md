# System Limitations & Production Hardening Gaps

1. **PDF-Only Attachment Scope:**
   - The intake pipeline intentionally extracts and processes `.pdf` (`application/pdf`) attachments only; `.docx`, `.xlsx`, `.csv`, and inline image attachments are skipped.

2. **Free-Tier API Quotas & Offline CPU Latency:**
   - **Azure Document Intelligence F0:** Limited to 500 free pages/month and rate-limited (`429`); when exhausted or when `LOCAL_ONLY=true`, the router automatically falls back to local CPU RapidOCR + OpenCV grid parsing.
   - **Gemini AI Studio Free Tier (`gemini-2.5-flash`):** Subject to RPM/TPM caps; `LOCAL_ONLY=true` routes Vision/LLM steps to local Ollama (`qwen2.5vl:7b`) or deterministic extractive synthesis.
   - **CPU Inference Latency:** First-run ONNX model initialization (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`, RapidOCR) downloads weights once; per-query CPU reranking adds ~0.6s on top of ~0.18s hybrid RRF retrieval.

3. **Extraction & Deterministic Synthesis Constraints:**
   - Complex dense multi-axis charts or hand-drawn diagrams rely on Vision LLM (`gemini-2.5-flash` or `qwen2.5vl:7b`); when `LOCAL_ONLY=true` without a running Ollama Vision server, those chart pages are explicitly flagged `needs_review` in `page_manifest` rather than silently dropped.
   - When both Gemini and Ollama are offline/unconfigured, `QAPipeline` falls back to deterministic extractive synthesis (accurate for direct verbatim lookups and negative-control abstention, while multi-step arithmetic `CalculationPlan` synthesis requires an active LLM or caller-supplied plan).

4. **Security & Production Hardening Gaps:**
   - FastAPI serves without built-in authentication, RBAC, TLS termination, or per-tenant isolation; a production deployment should place it behind an authenticated API gateway with TLS and tenant-scoped row-level security.
   - `docker-compose.yml` uses default local development database credentials (`postgres`/`postgres` on host port `55432`) and binds ClamAV on `3310` without network TLS; production deployments require secret rotation and private container networking.
