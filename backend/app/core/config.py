"""
Centralised configuration loaded from environment variables.

Using pydantic-settings ensures every required value is present and
correctly typed before the application starts.  Hard-coding values here
is intentionally forbidden; use .env or real environment variables.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    anthropic_api_key: str = Field(..., description="Anthropic API key")
    llm_model: str = Field("claude-sonnet-4-6", description="Claude model identifier")
    llm_max_tokens: int = Field(1024, ge=64, le=4096)
    llm_temperature: float = Field(0.3, ge=0.0, le=1.0)

    # ── Embeddings ────────────────────────────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API key for embeddings and LLM")
    openai_parse_model: str = Field("gpt-4o-mini", description="OpenAI model for chat completions")
    embedding_model: str = Field("text-embedding-3-large")
    embedding_batch_size: int = Field(32, ge=1, le=256)

    # ── Vector store (Qdrant) ────────────────────────────────────────────────
    qdrant_url: str = Field("http://localhost:6333")
    qdrant_api_key: str = Field("", description="Leave empty for local Qdrant")
    qdrant_collection_name: str = Field("support_docs")
    qdrant_cache_collection: str = Field("response_cache")
    cache_similarity_threshold: float = Field(0.95, ge=0.0, le=1.0)

    # Dimension must match the embedding model (text-embedding-3-large = 3072)
    embedding_dim: int = Field(3072)

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = Field("redis://localhost:6379", description="Redis connection URL")
    session_ttl_seconds: int = Field(86400, description="Conversation session TTL (default 24h)")

    # Local data directory for SQLite files (dedup, progress tracker)
    data_dir: Path = Field(Path("./data"))

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = Field(5, ge=1, le=20)
    retrieval_score_threshold: float = Field(0.35, ge=0.0, le=1.0)
    retrieval_low_confidence_threshold: float = Field(0.5, ge=0.0, le=1.0)
    # ── Server ────────────────────────────────────────────────────────────────
    host: str = Field("0.0.0.0")
    port: int = Field(8000, ge=1024, le=65535)
    workers: int = Field(4, ge=1, le=32)
    log_level: str = Field("INFO")
    log_format: str = Field("json")  # json | pretty

    # ── Security ──────────────────────────────────────────────────────────────
    api_secret_key: str = Field("", description="Legacy bearer token; empty = disabled")
    jwt_secret_key: str = Field("change-me-in-production", description="Secret used to sign JWTs")
    jwt_expire_hours: int = Field(24, ge=1, le=720, description="JWT lifetime in hours")
    allowed_origins: list[str] | str = Field(
        default=["http://localhost:8000", "http://127.0.0.1:8000"]
    )

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_allowed_origins(cls, v: object) -> list[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    # ── Performance / limits ──────────────────────────────────────────────────
    max_history_turns: int = Field(6, ge=0, le=20)
    max_input_length: int = Field(2000, ge=10, le=10_000)
    rate_limit_rpm: int = Field(30, ge=1, le=1000)

    # ── kg-pipeline chunking ──────────────────────────────────────────────────
    hybrid_chunk_max_tokens: int = Field(2048, ge=128, le=8192)
    use_docling: bool = Field(False, description="Route PDF/DOCX through Docling ML processor instead of pdfplumber/python-docx")
    # ── OCR ───────────────────────────────────────────────────────────────────
    ocr_llm_correct: bool = Field(True, description="Run LLM correction pass after OCR")
    ocr_s3_bucket: str = Field("", description="S3 bucket for OCR cache; empty = local cache")
    ocr_s3_prefix: str = Field("ocr_cache/")
    ocr_cache_dir: Path = Field(Path("./data/ocr_cache"))

    # ── AWS (for S3 OCR cache) ─────────────────────────────────────────────────
    aws_access_key_id: str = Field("")
    aws_secret_access_key: str = Field("")
    aws_region: str = Field("us-east-1")



    @field_validator("log_level")
    @classmethod
    def normalise_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @field_validator("log_format")
    @classmethod
    def normalise_log_format(cls, v: str) -> str:
        if v not in ("json", "pretty"):
            raise ValueError("log_format must be 'json' or 'pretty'")
        return v


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings singleton.  @lru_cache ensures the .env file is read
    exactly once per process lifetime, which is the correct behaviour for
    immutable runtime configuration.
    """
    return Settings()
