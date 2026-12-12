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

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8006

    # Privacy & fallback
    local_only: bool = False

    # AI providers
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    azure_doc_intel_endpoint: str = ""
    azure_doc_intel_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_vision_model: str = "qwen2.5vl:7b"

    # Local embeddings & reranker
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    reranker_model: str = "BAAI/bge-reranker-base"

    # Profiling & extraction thresholds
    native_text_min_chars: int = Field(default=50, ge=0)
    mixed_image_area_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    vector_outline_min_drawings: int = Field(default=50, ge=0)
    grid_table_min_drawings: int = Field(default=15, ge=0)
    render_dpi: int = Field(default=300, ge=72, le=600)
    max_chunk_tokens: int = Field(default=420, ge=1, le=512)
    confidence_escalation_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    sparse_text_min_chars: int = Field(default=10, ge=0)
    sparse_text_min_ink_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    incomplete_bbox_coverage_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    table_empty_cell_max_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    vision_max_retries: int = Field(default=1, ge=0, le=1)
    use_docling_pipeline: bool = False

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
