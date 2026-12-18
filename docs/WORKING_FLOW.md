# End-to-end working flow

How an incoming email with PDF attachments becomes verified answers. Each step names the code that does it.

```mermaid
flowchart TD
    A1[".eml via POST /api/v1/ingest or web UI"] --> B["Job queue<br/>src/jobs/queue.py"]
    B --> W["Worker<br/>src/worker.py"]
    W --> P
    A2[".eml via CLI ingest<br/>(runs directly, no queue)"] --> P["1. Parse email + thread<br/>src/intake/email_parser.py"]
    P --> S{"2. Malware scan<br/>ClamAV"}
    S -- infected / scanner down --> Q["Quarantined<br/>(fail closed)"]
    S -- clean --> PR["3. Profile every page<br/>page_profiler.py → page_manifest"]
    PR --> R["4. First-pass extraction<br/>router.py"]
    R --> C{"5. Completeness check<br/>completeness.py"}
    C -- passes --> OK["page: completed"]
    C -- fails --> E["6. Escalation<br/>docling_table → strip OCR → Azure → vision LLM"]
    E --> OK2["page: escalated / partially_completed / needs_review"]
    OK --> ST["7. Stitch tables across pages<br/>table_stitcher.py"]
    OK2 --> ST
    ST --> CH["8. Chunk<br/>chunker.py"]
    CH --> EM["9. Embed + index<br/>embedder.py → Postgres pgvector / tsvector / trgm"]
    EM --> DB[("Postgres")]

    QQ["Question<br/>answer-email / ask / POST /api/ask"] --> TR["10. Resolve thread directives<br/>thread_resolver.py"]
    TR --> PL["11. Plan extra searches<br/>Gemini, else Ollama"]
    PL --> RT["12. Hybrid search + rerank<br/>retriever.py"]
    DB --> RT
    RT --> SY["13. Write candidate answer<br/>Gemini → Ollama → extractive fallback"]
    SY --> V{"14. Deterministic verifier<br/>verifier.py + calculator.py"}
    V -- every check passes --> VA["VERIFIED"]
    V -- any check fails --> UA["UNSUPPORTED"]
    VA --> OUT["answers.json / API response / UI"]
    UA --> OUT
```

## Part A: ingest (email → searchable index)

| # | Step | What happens | Code |
|---|---|---|---|
| 0 | Submit | `.eml` comes in through `POST /api/v1/ingest` or the web UI on port 8006, which queue a job; `src.cli ingest` runs the same steps directly in the foreground. | `src/cli.py`, `src/api.py`, `src/jobs/queue.py` |
| 0b | Worker | Claims the job, keeps a heartbeat, reports stages `PROFILING → EXTRACTING → INDEXING → RESOLVING`, checkpoints each finished page so a crash resumes where it stopped. Jobs can be cancelled or retried. | `src/worker.py` |
| 1 | Parse email | Splits multi-`.eml` and quoted reply chains in UTC order, finds or creates the thread, stores each message and which message attached which PDF. Questions (Q1, Q2, …) and directives are parsed from the body. | `src/intake/email_parser.py`, `repository.ingest_eml_payloads` |
| 2 | Malware gate | Each attachment is streamed to ClamAV before any PDF library opens it. Infected → quarantined. ClamAV unreachable → fails closed. A scan receipt is stored. | `src/intake/malware_scanner.py` |
| 3 | Profile pages | Every physical page gets a profile: native text vs scanned, rotation, vector drawings, page type. Stored in `page_manifest`. | `src/extraction/page_profiler.py` |
| 4 | First-pass extraction | Clean upright digital page → **PyMuPDF** (text layer). Hybrid / mixed page → hybrid extractor. Scanned, rotated or table pages → rendered at 300 DPI, deskewed, then **docling + RapidOCR** (or Azure Layout if configured). Results are cached per page and extractor version. | `src/extraction/router.py`, `extractors/pymupdf_ext.py`, `extractors/docling_ext.py`, `extractors/azure_layout.py` |
| 5 | Completeness check | Compares ink on the page against what was extracted (uncovered text strips), confidence, coverage, and table anomalies: 1-column "tables", sparse generic headers, shifted/empty columns, chart axis taken as a table (`chart_axis_table`), table text lost from cells (`table_text_loss`), chart fragments. | `src/extraction/completeness.py` |
| 6 | Escalation | Only when step 5 fails, in order: docling table mode → OCR of uncovered text strips → Azure Layout (if configured) → **vision LLM** (Gemini / Ollama), first on cropped regions, the whole page when a table anomaly is present. Charts come back as `x_axis / series / value` tables; values read off the scale are marked `~`. Final page status: `completed`, `escalated`, `partially_completed`, `needs_review` or `failed`. Nothing is silently dropped. | `router.py`, `extractors/vision_llm.py` |
| 6b | Manual re-read | `src.cli retry-needs-review <source_id>` re-runs pages marked `needs_review`. | `src/cli.py` |
| 7 | Stitch tables | Joins tables that continue across pages, dropping repeated headers. | `src/extraction/table_stitcher.py` |
| 8 | Chunk | Units are put into reading order (columns, running headers/footers), section headings are attached, prose is split to ≤ 420 tokens, tables are stored whole in `structured_tables` plus row-group chunks that repeat the header and carry the table's title. | `src/indexing/chunker.py` |
| 9 | Embed + index | `BAAI/bge-base-en-v1.5` (768-dim) embeddings into pgvector (HNSW), plus `tsvector` full text and `pg_trgm`. The index metadata lock refuses a different embedding model. | `src/indexing/embedder.py`, `repository.index_source` |

## Part B: answer (question → verified answer)

| # | Step | What happens | Code |
|---|---|---|---|
| 10 | Resolve thread | Works out which instructions in the email thread are still active vs superseded, and any constraints (period, entity, units). Done once per thread. | `src/qa/thread_resolver.py` |
| 11 | Plan searches | For questions that need evidence from more than one place (e.g. a figure **and** the balance sheet), Gemini, or local Ollama when offline, writes up to 3 extra search queries. Failure → just one search. | `QAPipeline._plan_searches` in `src/qa/verifier.py` |
| 12 | Hybrid search | For each query: dense vector, `tsvector`, trigram, exact identifier / currency / contact lookup and positional search, fused with Reciprocal Rank Fusion, then the top candidates are reranked with `BAAI/bge-reranker-base`. Parent tables and footnotes are added. Planned results are merged after the question's own top 4. | `src/qa/retriever.py`, `retrieve_for_question` Then follows cross-references (`section_references`: "Note 10", "Annex C", a statement row's Note column, built at indexing time) from the retrieved evidence and adds the referenced sections' tables, each ranked with the chunk that refers to it. |
| 13 | Write candidate | A bounded prompt (16,000 tokens for Gemini; for Ollama, its context minus its reply: 16,384 − 4,096 = 12,288 by default). When over budget it first drops chunks that repeat rows of a table already in the prompt, then footnotes, then the lowest-ranked chunk or table (a table ranks with its best chunk), and only then shortens big tables. It adds "table_checks" (src/qa/table_checks.py): computed totals that do not add up, balances that do not roll forward and items with different amounts across the prompt's tables, for the model to explain. It asks the model for an answer with cited chunk IDs and reported values. No model available → extractive fallback. Calculations are written as a plan, not as numbers. | `QAPipeline._synthesize` |
| 14 | Verify (no AI) | Every cited chunk exists; every value appears word for word in its chunk; period and entity match; signs and units agree; calculations are re-run with `Decimal` in a restricted AST evaluator; a chart estimate (`~`) can't be cited as exact. All pass → **VERIFIED**, otherwise **UNSUPPORTED** with the failure reasons. | `src/qa/verifier.py`, `src/qa/calculator.py` |
| 15 | Output | Answers are saved to the database and returned: `answers.json` (`answer-email`), JSON (`ask`), or the API / web UI. | `persist_answer`, `src/api.py` |

## Ways to run it

| Entry point | Command / URL |
|---|---|
| Ingest an email | `uv run python -m src.cli ingest <file.eml>` |
| Answer every question in the email | `uv run python -m src.cli answer-email <thread_id> -o answers.json` |
| Ask one question | `uv run python -m src.cli ask <thread_id> "<question>"` |
| Re-read pages needing review | `uv run python -m src.cli retry-needs-review <source_id>` |
| Check DB vs disk after a restart | `uv run python -m src.cli verify-readback <thread_id>` |
| Benchmark | `uv run python -m src.cli evaluate ...` |
| Background worker | `uv run python -m src.cli worker` |
| Web UI + API (has its own worker) | `uvicorn src.api:app --port 8006` → `http://localhost:8006` |

Main API routes: `POST /api/v1/ingest`, `GET /api/v1/jobs/{id}`, `POST /api/v1/jobs/{id}/cancel|retry`, `GET /api/threads`, `GET /api/threads/{id}/status`, `POST /api/threads/{id}/answer-all`, `POST /api/ask`, `GET /api/sources/{id}/pages/{n}/inspect`.

## External services

| Service | Used for | If missing |
|---|---|---|
| Postgres 16 + pgvector (docker, port 55432) | everything stored | nothing works |
| ClamAV `clamd` | malware gate | ingest fails closed |
| Gemini (`GEMINI_API_KEY`, needs `SSL_CERT_FILE` on this network) | vision re-reads, search planning, answer writing | falls back to Ollama |
| Ollama (`LOCAL_ONLY=true` or no Gemini key) | same, locally | escalated pages stay `needs_review`; answers use the extractive fallback |
| Azure Document Intelligence (optional) | layout OCR | docling + RapidOCR is used |
