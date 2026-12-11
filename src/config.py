"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field, computed_field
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
    clamd_timeout_sec: float = 30.0

    # Local storage
    data_dir: Path = Path("data")
    raw_attachments_dir: Path = Path("data/raw_attachments")
    quarantine_dir: Path = Path("data/quarantine")

    # Privacy & fallback
    local_only: bool = False

    # AI providers
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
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
    max_chunk_tokens: int = Field(default=420, ge=1, le=512)
    confidence_escalation_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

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
        """Create local data, attachment, and quarantine directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_attachments_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
