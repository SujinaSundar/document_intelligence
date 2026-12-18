"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from pydantic import AliasChoices, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for database, ClamAV, storage, AI providers, and thresholds."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    postgres_host: str = "localhost"
    postgres_port: int = 55432
    postgres_db: str = "email_intel"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    database_url: str | None = None
    db_pool_min_size: int = Field(default=1, ge=1, le=32)
    db_pool_max_size: int = Field(default=10, ge=1, le=64)

    # ClamAV
    clamd_host: str = "localhost"
    clamd_port: int = 3310
    clamav_timeout_seconds: float = Field(
        default=60.0,
        gt=0.0,
        validation_alias=AliasChoices(
            "CLAMAV_TIMEOUT_SECONDS",
            "clamav_timeout_seconds",
            "CLAMD_TIMEOUT_SEC",
            "clamd_timeout_sec",
        ),
    )

    @property
    def clamd_timeout_sec(self) -> float:
        """Backward-compatible alias for clamav_timeout_seconds."""
        return self.clamav_timeout_seconds

    # Local storage
    data_dir: Path = Path("data")
    raw_attachments_dir: Path = Path("data/raw_attachments")
    quarantine_dir: Path = Path("data/quarantine")
    extraction_cache_dir: Path = Path("data/cache/extraction")
    job_spool_dir: Path = Path("data/job_spool")

    # Durable async job worker
    job_lease_seconds: int = Field(default=120, ge=10, le=3600)
    job_heartbeat_interval_seconds: float = Field(default=15.0, ge=1.0, le=600.0)
    job_max_retries: int = Field(default=3, ge=0, le=20)
    job_retry_base_delay_seconds: float = Field(default=5.0, ge=0.1, le=300.0)
    enable_embedded_worker: bool = True

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8006

    # Privacy & fallback
    local_only: bool = False

    # AI providers
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    # page reading can need a different model than QA; empty means gemini_model
    gemini_vision_model: str = ""
    # model for the answer step's retry after the first call fails (a separate capacity pool); empty = same model
    gemini_qa_fallback_model: str = ""
    qa_retry_delay_seconds: float = 3.0
    # QA synthesis context budget for Gemini (its context window is far larger; 16k keeps cross-referenced tables of
    # multi-part questions); Ollama's is ollama_num_ctx - ollama_num_predict (its context also holds the output)
    gemini_qa_prompt_max_tokens: int = Field(default=16000, ge=2000, le=200000)
    azure_doc_intel_endpoint: str = ""
    azure_doc_intel_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_vision_model: str = "qwen2.5vl:7b"
    # Ollama's default context (a few thousand tokens) is shared by the page image, prompt and output, so dense
    # pages came back as JSON cut off mid-string; raise the context and cap the output explicitly.
    ollama_num_ctx: int = Field(default=16384, ge=2048, le=131072)
    ollama_num_predict: int = Field(default=4096, ge=256, le=65536)
    # Comma-separated Ollama vision models tried in order when OLLAMA_VISION_MODEL fails on a page
    ollama_vision_fallback_models: str = ""

    # Local embeddings & reranker
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    reranker_model: str = "BAAI/bge-reranker-base"
    # Optional command starting the remote GPU OCR worker (gpu_run/gpu_infer_server.py, e.g. via ssh);
    # empty = RapidOCR runs on the local CPU
    gpu_infer_cmd: str = ""

    # Profiling & extraction thresholds
    native_text_min_chars: int = Field(default=50, ge=0)
    mixed_image_area_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    vector_outline_min_drawings: int = Field(default=50, ge=0)
    grid_table_min_drawings: int = Field(default=15, ge=0)
    render_dpi: int = Field(default=300, ge=72, le=600)
    max_chunk_tokens: int = Field(default=420, ge=1, le=512)
    confidence_escalation_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    unit_outlier_confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    sparse_text_min_chars: int = Field(default=10, ge=0)
    sparse_text_min_ink_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    incomplete_bbox_coverage_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    table_empty_cell_max_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    vision_max_retries: int = Field(default=1, ge=0, le=1)
    use_docling_pipeline: bool = False

    # Epic 4: Bounded concurrency, VLM rate limiting & batching
    extraction_ocr_workers: int = Field(default=1, ge=1, le=8)
    vlm_rpm_limit: int = Field(default=15, ge=0, le=600)
    vlm_max_concurrency: int = Field(default=2, ge=1, le=8)
    enable_region_cropped_vlm: bool = True
    embed_batch_size: int = Field(default=64, ge=1, le=512)
    embed_onnx_threads: int = Field(default=0, ge=0, le=32)

    # Epic 6: Security, tenant-ready auth & hardening
    api_auth_enabled: bool = False
    api_key: str = ""
    default_tenant_id: str = "00000000-0000-0000-0000-000000000001"
    max_upload_bytes: int = Field(default=104_857_600, ge=1024)
    max_pdf_pages: int = Field(default=1000, ge=1, le=5000)
    enable_prompt_injection_delimiters: bool = True
    log_format_json: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def effective_database_url(self) -> str:
        """Return explicit DATABASE_URL or assemble it from PostgreSQL fields."""
        if self.database_url:
            return self.database_url
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def ensure_directories(self) -> None:
        """Create local data, attachment, quarantine, and cache directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_attachments_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_cache_dir.mkdir(parents=True, exist_ok=True)
        self.job_spool_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
