"""Configuration validation and secret handling."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import SCHEMA_EMBEDDING_DIMENSIONS, Settings

GOOD_URL = "postgresql+psycopg://user:s3cret-pw@db.internal:5432/supportlens"


def build(**overrides: object) -> Settings:
    return Settings(_env_file=None, database_url=GOOD_URL, **overrides)  # type: ignore[arg-type,call-arg]


def test_defaults_match_spec_contract() -> None:
    s = build()
    assert s.embedding_dimensions == SCHEMA_EMBEDDING_DIMENSIONS == 384
    assert (s.chunk_size_tokens, s.chunk_overlap_tokens) == (450, 80)
    assert (s.retrieval_dense_top_k, s.retrieval_bm25_top_k) == (12, 12)
    assert (s.retrieval_rrf_k, s.retrieval_final_top_k) == (60, 5)
    assert s.default_demo_tenant_id == "tenant_northstar"
    assert s.demo_auth_mode is True


def test_database_url_is_required() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://user:pw@host/db",  # wrong driver (psycopg2 default)
        "mysql+pymysql://user:pw@host/db",
        "sqlite:///x.db",
    ],
)
def test_database_url_must_use_psycopg_postgres(url: str) -> None:
    with pytest.raises(ValidationError, match="psycopg"):
        Settings(_env_file=None, database_url=url)  # type: ignore[call-arg]


def test_database_url_must_name_a_database() -> None:
    with pytest.raises(ValidationError, match="database"):
        Settings(_env_file=None, database_url="postgresql+psycopg://u:p@host:5432/")  # type: ignore[call-arg]


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS"):
        build(chunk_size_tokens=100, chunk_overlap_tokens=100)


def test_embedding_dimension_must_match_schema() -> None:
    with pytest.raises(ValidationError, match="vector\\(384\\)"):
        build(embedding_dimensions=768)


def test_demo_auth_is_refused_in_production() -> None:
    with pytest.raises(ValidationError, match="DEMO_AUTH_MODE"):
        build(app_env="production", demo_auth_mode=True)
    assert build(app_env="production", demo_auth_mode=False).app_env == "production"


def test_langfuse_requires_credentials_when_enabled() -> None:
    with pytest.raises(ValidationError, match="LANGFUSE"):
        build(langfuse_enabled=True)


def test_unknown_llm_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        build(llm_provider="skynet")


@pytest.mark.parametrize("provider", ["google", "anthropic", "openai"])
def test_only_groq_is_a_supported_runtime_provider(provider: str) -> None:
    """Day 3: Groq is the sole runtime LLM provider; others are rejected at startup."""
    with pytest.raises(ValidationError):
        build(llm_provider=provider)
    assert build().llm_provider == "groq"


def test_public_view_never_contains_secrets_or_db_password() -> None:
    s = build(groq_api_key="gsk_super-secret-groq-key")
    rendered = repr(s.public_view())
    for secret in ("gsk_super-secret-groq-key", "s3cret-pw"):
        assert secret not in rendered
    assert "groq_api_key" not in s.public_view()
    assert s.public_view()["database_url"].startswith("postgresql+psycopg://user:***@")


def test_secret_fields_are_masked_in_repr() -> None:
    s = build(groq_api_key="gsk_super-secret-groq-key")
    assert "gsk_super-secret-groq-key" not in repr(s)
    assert "gsk_super-secret-groq-key" not in str(s.model_dump())


def test_llm_configured_requires_both_key_and_model() -> None:
    assert build().llm_configured is False
    assert build(groq_api_key="k").llm_configured is False  # key but no model
    assert build(llm_model="m").llm_configured is False  # model but no key
    assert build(groq_api_key="k", llm_model="m").llm_configured is True
    assert build(groq_api_key="   ", llm_model="m").llm_configured is False  # blank key
    assert build(groq_api_key="k", llm_model="  ").llm_configured is False  # blank model


def test_llm_tuning_defaults_and_bounds() -> None:
    s = build()
    assert (s.llm_temperature, s.llm_timeout_seconds, s.llm_max_retries) == (0.1, 45, 2)
    assert s.llm_structured_output_mode == "auto" and s.analysis_max_seconds == 120
    with pytest.raises(ValidationError):
        build(llm_max_retries=99)
    with pytest.raises(ValidationError):
        build(llm_structured_output_mode="yaml")
    with pytest.raises(ValidationError):
        build(analysis_max_seconds=1)
