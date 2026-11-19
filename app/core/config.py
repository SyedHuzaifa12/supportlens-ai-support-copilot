"""Application configuration, loaded from environment variables (and an optional ``.env``).

Configuration is validated once at startup so a bad value fails fast with a clear message
instead of surfacing deep inside a request. Secrets are ``SecretStr`` and are never part of
:meth:`Settings.public_view`, which is the only representation that may be logged or returned
by an endpoint.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

#: Width of the ``document_chunks.embedding`` column created by the initial migration.
#: Changing the embedding model to a different width requires a new migration.
SCHEMA_EMBEDDING_DIMENSIONS = 384


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # `.env` also carries docker-compose-only variables (POSTGRES_*, *_HOST_PORT).
        extra="ignore",
    )

    # --- application ---
    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "SupportLens"
    api_host: str = "0.0.0.0"  # noqa: S104 - container bind address, published via compose
    api_port: int = Field(8000, ge=1, le=65535)
    ui_port: int = Field(8501, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- database ---
    database_url: str
    db_pool_size: int = Field(5, ge=1, le=50)
    db_statement_timeout_ms: int = Field(15_000, ge=100)
    # Bounds how long a dead/filtered database can stall a request or the readiness probe.
    db_connect_timeout_seconds: int = Field(5, ge=1, le=60)

    # --- LLM provider ---
    # Groq is the ONLY runtime provider for the MVP; any other value is rejected at startup.
    llm_provider: Literal["groq"] = "groq"
    #: Groq model id. Deliberately has no default: a model that is valid today may be retired
    #: tomorrow, so the operator must choose one that their account can use.
    llm_model: str = ""
    llm_temperature: float = Field(0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(45, ge=1)
    #: Retries for *transient* provider failures (timeout, 429, 5xx, connection errors).
    llm_max_retries: int = Field(2, ge=0, le=5)
    #: Extra attempts when the model's output is malformed or fails validation.
    llm_max_repair_attempts: int = Field(2, ge=0, le=3)
    #: Includes reasoning tokens for reasoning models, so keep it generous.
    llm_max_output_tokens: int = Field(3000, ge=256, le=32768)
    #: Passed through for models that support it ("" = provider default).
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = ""
    #: auto = strict JSON Schema, falling back to JSON Object mode when the model rejects it.
    llm_structured_output_mode: Literal["auto", "json_schema", "json_object"] = "auto"
    groq_api_key: SecretStr | None = None

    # --- analysis workflow ---
    #: Upper bound for one ticket analysis (all nodes together).
    analysis_max_seconds: int = Field(120, ge=10, le=900)

    # --- RAG ---
    #: Hugging Face cache root. Same variable the HF libraries read (HF_HOME) so the model
    #: loader, the prefetch command and the Docker volume mount all agree on one location.
    hf_home: str | None = None
    embedding_provider: Literal["sentence_transformers"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    #: Pinned Hugging Face commit SHA. Empty = whatever `main` resolved to at prefetch time
    #: (the resolved SHA is always reported in diagnostics).
    embedding_revision: str = ""
    embedding_dimensions: int = Field(SCHEMA_EMBEDDING_DIMENSIONS, ge=1)
    #: BGE models are trained with this instruction on *queries only* (not on documents).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = Field(32, ge=1, le=256)
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_revision: str = ""
    #: How many of the top fused (RRF) candidates are sent to the cross-encoder.
    reranker_candidate_top_n: int = Field(20, ge=1, le=100)
    retrieval_dense_top_k: int = Field(12, ge=1)
    retrieval_bm25_top_k: int = Field(12, ge=1)
    retrieval_rrf_k: int = Field(60, ge=1)
    retrieval_final_top_k: int = Field(5, ge=1)
    #: Token budget for the evidence context handed to downstream prompts.
    context_token_budget: int = Field(1800, ge=100)
    chunk_size_tokens: int = Field(450, ge=50)
    chunk_overlap_tokens: int = Field(80, ge=0)

    # --- optional tracing ---
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = ""

    # --- demo identity (not production authentication) ---
    demo_auth_mode: bool = True
    #: Slug (``tenants.slug``) of the tenant used when a request names no demo user.
    default_demo_tenant_id: str = "tenant_northstar"

    @field_validator("hf_home", mode="before")
    @classmethod
    def _blank_hf_home_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("database_url")
    @classmethod
    def _database_url_is_postgres_psycopg(cls, value: str) -> str:
        url = make_url(value)
        # Require the driver to be *named*: a bare "postgresql://" selects psycopg2 or psycopg
        # depending on the SQLAlchemy version, which is exactly the ambiguity to avoid.
        if url.drivername != "postgresql+psycopg":
            raise ValueError(
                "DATABASE_URL must use the psycopg v3 driver, e.g. "
                "'postgresql+psycopg://user:pass@host:5432/dbname'"
            )
        if not url.database:
            raise ValueError("DATABASE_URL must name a database")
        return value

    @model_validator(mode="after")
    def _cross_field_rules(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.retrieval_final_top_k > self.reranker_candidate_top_n:
            raise ValueError(
                "RETRIEVAL_FINAL_TOP_K cannot exceed RERANKER_CANDIDATE_TOP_N "
                "(the reranker can only choose among the candidates it is given)"
            )
        if self.embedding_dimensions != SCHEMA_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS={self.embedding_dimensions} does not match the "
                f"vector({SCHEMA_EMBEDDING_DIMENSIONS}) column in the database schema; "
                "a different width needs a new Alembic migration."
            )
        if self.app_env == "production" and self.demo_auth_mode:
            raise ValueError(
                "DEMO_AUTH_MODE must be false when APP_ENV=production: the demo identity "
                "mechanism is not real authentication."
            )
        if self.langfuse_enabled and not (
            self.langfuse_public_key and self.langfuse_secret_key and self.langfuse_host
        ):
            raise ValueError(
                "LANGFUSE_ENABLED=true requires LANGFUSE_PUBLIC_KEY, "
                "LANGFUSE_SECRET_KEY and LANGFUSE_HOST"
            )
        return self

    # ------------------------------------------------------------------
    def public_view(self) -> dict[str, Any]:
        """Configuration that is safe to log: no secrets, DB password masked."""
        secret_fields = {
            name
            for name, field in type(self).model_fields.items()
            if field.annotation in (SecretStr | None, SecretStr)
        }
        data = self.model_dump(exclude=secret_fields)
        data["database_url"] = make_url(self.database_url).render_as_string(hide_password=True)
        data["llm_configured"] = self.llm_configured
        return data

    @property
    def llm_configured(self) -> bool:
        """True when a live Groq analysis could be attempted (key *and* model are set)."""
        key = self.groq_api_key
        return bool(key and key.get_secret_value().strip()) and bool(self.llm_model.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Tests build their own :class:`Settings` instead."""
    return Settings()
