"""Application configuration, loaded from environment variables (and an optional ``.env``).

Configuration is validated once at startup so a bad value fails fast with a clear message
instead of surfacing deep inside a request. Secrets are ``SecretStr`` and are never part of
:meth:`Settings.public_view`, which is the only representation that may be logged or returned
by an endpoint.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import make_url

#: Width of the ``document_chunks.embedding`` column created by the initial migration.
#: Changing the embedding model to a different width requires a new migration.
SCHEMA_EMBEDDING_DIMENSIONS = 384

#: scheme://host[:port] and nothing else (no ``*``, path, query or trailing slash)
_ORIGIN = re.compile(r"^https?://[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?(:\d{1,5})?$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,
        # `.env` also carries docker-compose-only variables (POSTGRES_*, *_HOST_PORT).
        extra="ignore",
    )

    # --- application ---
    #: ``demo`` = a publicly reachable deployment of the *synthetic* demo; ``production`` = customer
    #: data. Both are public-facing, so both require ``AUTH_MODE=supabase`` (verified JWTs): the
    #: ``X-Demo-User`` selector is a development convenience and never authentication.
    app_env: Literal["development", "test", "demo", "production"] = "development"
    app_name: str = "SupportLens"
    api_host: str = "0.0.0.0"  # noqa: S104 - container bind address, published via compose
    api_port: int = Field(8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    #: Exact browser origins allowed to call the API (comma-separated in the environment),
    #: e.g. ``https://my-site.netlify.app,http://localhost:5173``. Empty = no CORS headers at
    #: all (same-origin only). A wildcard is rejected: CORS is not authentication.
    cors_allow_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- database ---
    database_url: str
    db_pool_size: int = Field(5, ge=1, le=50)
    db_statement_timeout_ms: int = Field(15_000, ge=100)
    # Bounds how long a dead/filtered database can stall a request or the readiness probe.
    db_connect_timeout_seconds: int = Field(5, ge=1, le=60)

    # --- LLM provider ---
    # Groq is the only *primary* provider; any other value is rejected at startup. An optional
    # Gemini fallback is configured separately below.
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

    # --- optional fallback LLM (explicit opt-in; nothing is sent to Google unless set) ---
    #: Provider that takes over when the primary cannot serve a request (timeout, rate limit,
    #: outage, request too large). Never used for bad credentials or invalid model output.
    #: Customer ticket context is sent to this provider when it is used.
    llm_fallback_provider: Literal["", "google"] = ""
    #: Gemini model id. No default for the same reason as ``llm_model``.
    llm_fallback_model: str = ""
    #: ``GEMINI_API_KEY`` is accepted as an alias (Google's own SDK name for it).
    google_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY")
    )

    # --- PII / secret masking (Day 4) ---
    #: Extra regular expressions to mask at the LLM, log and trace boundaries (in addition to the
    #: built-in email/phone/token/password rules). JSON list in the environment.
    redaction_extra_patterns: list[str] = Field(default_factory=list)
    #: Extra mapping-key names whose values are always masked (for example ``ssn``).
    redaction_sensitive_fields: list[str] = Field(default_factory=list)

    # --- analysis workflow ---
    #: Upper bound for one ticket analysis (all nodes together).
    analysis_max_seconds: int = Field(120, ge=10, le=900)

    # --- Evidence Agent (optional; docs/09_AGENTIC_UPGRADE_IMPLEMENTATION_PLAN.md section 4) ---
    #: Off by default: the original deterministic ``assemble()`` collection stays the default path.
    evidence_agent_enabled: bool = False
    #: Hard cap on model requests (each may request tool calls). The ceiling is 4.
    evidence_max_rounds: int = Field(4, ge=1, le=4)
    #: Cap on executed tool calls per run (sequential; extras are recorded as SKIPPED).
    evidence_max_tool_calls: int = Field(6, ge=1, le=8)
    #: Input+output tokens the agent may spend across all of its requests (provider-reported).
    evidence_max_tokens: int = Field(9000, ge=1000, le=16000)
    #: Wall-clock budget of the agent, further capped by what the run has left minus the reserve
    # below.
    evidence_agent_deadline_seconds: int = Field(60, ge=5, le=180)
    #: Time that must remain for the nodes after evidence collection (classification is already
    # done).
    evidence_downstream_reserve_seconds: int = Field(75, ge=0, le=600)
    #: Per-tool database statement timeout.
    evidence_tool_timeout_seconds: int = Field(3, ge=1, le=15)
    #: Longest tool result handed back to the model (items are dropped, never cut mid-record).
    evidence_max_result_chars: int = Field(1600, ge=400, le=4000)

    # --- Supervisor (optional; docs/09 section 8) ---
    #: ``deterministic`` = today's fixed node order (the default and the instant rollback).
    #: ``supervisor`` = the same nodes, ordered by a policy gate that asks the model only at a
    #: genuine choice point (two or more eligible workers).
    orchestration_mode: Literal["deterministic", "supervisor"] = "deterministic"
    #: Input + output tokens of every LLM call of one run (all workers, repairs included). Optional
    #: workers and supervisor calls are skipped when they would not fit; mandatory ones never are.
    run_token_budget: int = Field(45_000, ge=5_000, le=200_000)
    #: Worker dispatches per run (the mandatory path takes 7; optional workers add up to 3).
    max_worker_steps: int = Field(12, ge=8, le=14)
    #: Supervisor LLM routing calls per run (there are at most 3 genuine choice points).
    supervisor_max_decisions: int = Field(4, ge=0, le=6)

    # --- Critic (optional; docs/09 section 9) ---
    #: Off by default. When on, a diagnosis that meets the deterministic criteria (a low- or
    #: medium-confidence DIAGNOSED result, several possible causes, or a high-risk category) gets
    #: one independent review, and a contradicted one gets at most one revision. The final
    #: verification always still runs.
    critic_enabled: bool = False
    #: Categories that always get a review, whatever the confidence (empty = none).
    critic_high_risk_categories: list[
        Literal["AUTHENTICATION", "RATE_LIMIT", "FIELD_MAPPING", "SYNC_FAILURE", "UNKNOWN"]
    ] = Field(default_factory=list)

    # --- Knowledge Agent: adaptive retrieval (optional; docs/09 section 7) ---
    #: Off by default: the first-pass retrieval stays the whole retrieval step. When on, a weak
    #: first pass may trigger at most ONE extra attempt with a model-rewritten query (a
    #: compile-time constant, not a setting).
    knowledge_agent_enabled: bool = False
    #: W2 (low top score): flag a first pass whose best cross-encoder score is below this logit.
    #: ``None`` = the criterion is OFF. No universal value exists (scores are logits, not
    #: probabilities); it may only be set from a calibration on the development split.
    knowledge_weak_score_threshold: float | None = None
    #: W3 (thin coverage): flag a first pass with fewer distinct documents than this.
    #: ``None`` = the criterion is OFF, for the same reason.
    knowledge_min_distinct_docs: int | None = Field(None, ge=1, le=10)
    #: Time the run must still have after the rewrite and the second retrieval for the nodes that
    #: follow (diagnosis, drafting, verification). Without it the extra attempt is skipped.
    knowledge_downstream_reserve_seconds: int = Field(60, ge=0, le=600)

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

    # --- authentication ---
    #: ``demo_header`` = development identity selector (``X-Demo-User``), allowed only when
    #: ``APP_ENV`` is ``development`` or ``test``. ``supabase`` = every protected request must carry
    #: a Supabase Auth access token (``Authorization: Bearer``) verified against the project's JWKS;
    #: ``X-Demo-User`` is then refused outright.
    auth_mode: Literal["demo_header", "supabase"] = "demo_header"
    #: Supabase project URL, e.g. ``https://<project-ref>.supabase.co`` (a public value, not a
    #: secret). Issuer and JWKS URL are derived from it. ``https`` is required outside development.
    supabase_url: str = ""
    #: Expected ``aud`` claim; Supabase issues ``authenticated`` to signed-in users (anonymous too).
    supabase_jwt_audience: str = "authenticated"
    #: How long fetched signing keys are cached before they are re-fetched.
    supabase_jwks_cache_seconds: int = Field(600, ge=30, le=86_400)
    #: Clock skew tolerated on ``exp``/``iat``/``nbf``.
    supabase_jwt_leeway_seconds: int = Field(30, ge=0, le=120)
    #: Requests per minute allowed per verified JWT subject (in-process sliding window; 429 above).
    public_demo_rate_limit_per_minute: int = Field(120, ge=10, le=10_000)

    # --- SaaS workspaces (Phase 5, docs/21) ---
    #: Public origin of the frontend, used to build invitation and OAuth-callback links and as the
    #: redirect allow-list. Empty = links are returned as paths only.
    frontend_base_url: str = ""
    #: Organizations one account may create (abuse bound; joining by invitation is not limited).
    max_organizations_per_account: int = Field(5, ge=1, le=100)
    invitation_ttl_hours: int = Field(168, ge=1, le=720)
    #: Kill switch for customer analyses (the demo tenant is unaffected).
    saas_analysis_enabled: bool = True
    #: Global emergency circuit breaker: provider tokens per UTC day across ALL organizations
    #: (0 = off). Reaching it refuses new analyses and stops in-flight ones before the next call.
    llm_global_daily_token_budget: int = Field(0, ge=0)
    #: Per-plan entitlements (JSON in the environment). Unknown plans get ``trial``.
    plan_limits: dict[str, dict[str, int]] = Field(
        default_factory=lambda: {
            "trial": {
                "daily_analyses": 25,
                "daily_tokens": 300_000,
                "max_concurrent_jobs": 2,
                "max_documents": 50,
                "max_storage_bytes": 25_000_000,
                "max_members": 10,
            },
            "demo": {
                "daily_analyses": 50,
                "daily_tokens": 500_000,
                "max_concurrent_jobs": 2,
                "max_documents": 0,
                "max_storage_bytes": 0,
                "max_members": 0,
            },
        }
    )
    #: ``memory`` = per-process counters (single instance); ``postgres`` = shared by every instance.
    rate_limit_backend: Literal["memory", "postgres"] = "memory"
    analysis_rate_limit_per_org_per_minute: int = Field(10, ge=1, le=1000)
    analysis_rate_limit_per_user_per_minute: int = Field(5, ge=1, le=1000)
    write_rate_limit_per_org_per_minute: int = Field(60, ge=1, le=10_000)
    webhook_rate_limit_per_connection_per_minute: int = Field(120, ge=1, le=10_000)

    # --- background jobs / worker ---
    analysis_job_attempt_limit: int = Field(3, ge=1, le=10)
    sync_job_attempt_limit: int = Field(8, ge=1, le=20)
    ingest_job_attempt_limit: int = Field(3, ge=1, le=10)
    #: A running job whose heartbeat is older than this is recovered (requeued or dead).
    job_stale_seconds: int = Field(120, ge=30, le=3600)
    worker_heartbeat_seconds: int = Field(15, ge=1, le=300)
    worker_poll_seconds: float = Field(2.0, ge=0.1, le=60)
    #: Base of the exponential retry backoff (seconds); capped at 15 minutes.
    job_retry_base_seconds: int = Field(30, ge=1, le=900)
    #: Finished jobs, run events and rate-limit windows older than this are pruned by the worker.
    job_retention_days: int = Field(30, ge=1, le=3650)

    # --- customer document uploads ---
    max_upload_bytes: int = Field(2_000_000, ge=1_000, le=10_000_000)
    #: ``database`` = bytes in ``document_objects`` (works for API + worker on separate hosts);
    #: ``supabase`` = private Supabase Storage bucket via the server-only service-role key.
    storage_backend: Literal["database", "supabase"] = "database"
    supabase_storage_bucket: str = "supportlens-documents"
    #: Server-only Supabase secret (Storage objects, and Auth admin deletion on account deletion).
    #: NEVER put this in the frontend. Unset = those features report "not configured".
    supabase_service_role_key: SecretStr | None = None
    #: HMAC key for short-lived document links. Required outside development/test.
    document_url_signing_key: SecretStr | None = None
    document_url_ttl_seconds: int = Field(300, ge=30, le=3600)

    # --- Zendesk (docs/18 D) ---
    zendesk_client_id: str = ""
    zendesk_client_secret: SecretStr | None = None
    #: Must equal the redirect URL registered in the Zendesk OAuth client (the frontend's
    #: ``/integrations/zendesk/callback`` page).
    zendesk_redirect_uri: str = ""
    #: D-3: allow the single approved write (an internal note). Off = read-only scopes only.
    zendesk_note_write_enabled: bool = False
    zendesk_sync_max_pages_per_job: int = Field(10, ge=1, le=100)
    zendesk_sync_max_comment_fetches: int = Field(50, ge=0, le=1000)
    zendesk_http_timeout_seconds: float = Field(15.0, ge=1, le=60)
    #: AES-256-GCM keyring for stored credentials: ``kid:base64key[,kid:base64key...]``; the first
    #: key encrypts, all keys decrypt (rotation). Generate with
    #: ``python -m app.core.crypto generate-key``.
    integration_encryption_keys: SecretStr | None = None

    # --- error monitoring (optional) ---
    #: Sentry DSN; used only if the ``sentry_sdk`` package is installed (not in the default locks).
    sentry_dsn: SecretStr | None = None

    # --- demo identity (not production authentication) ---
    demo_auth_mode: bool = True
    #: Slug (``tenants.slug``) of the tenant used when a request names no demo user. With
    #: ``AUTH_MODE=supabase`` it is the one tenant public demo visitors can read (server-side
    #: mapping; a client can never choose a tenant).
    default_demo_tenant_id: str = "tenant_northstar"

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _split_and_check_origins(cls, value: object) -> object:
        items = [part.strip() for part in value.split(",")] if isinstance(value, str) else value
        if not isinstance(items, list | tuple):
            return value
        origins = [str(i).strip() for i in items if str(i).strip()]
        for origin in origins:
            if not _ORIGIN.match(origin):
                raise ValueError(
                    f"CORS_ALLOW_ORIGINS entries must be exact origins like "
                    f"https://app.example.com or http://localhost:5173 (no wildcard, path or "
                    f"trailing slash); got {origin!r}"
                )
        return list(dict.fromkeys(origins))

    @field_validator("supabase_url", mode="before")
    @classmethod
    def _check_supabase_url(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        url = value.strip().rstrip("/")
        if url and not _ORIGIN.match(url):
            raise ValueError(
                "SUPABASE_URL must be the project origin only, e.g. https://abcd1234.supabase.co "
                f"(no path, query or wildcard); got {url!r}"
            )
        return url

    @field_validator(
        "supabase_service_role_key",
        "document_url_signing_key",
        "zendesk_client_secret",
        "integration_encryption_keys",
        "sentry_dsn",
        mode="before",
    )
    @classmethod
    def _blank_secret_is_unset(cls, value: object) -> object:
        """``NAME=`` (as in .env.example) means "not configured", never an empty secret."""
        return None if isinstance(value, str) and not value.strip() else value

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
        if self.app_env in ("demo", "production") and self.auth_mode != "supabase":
            raise ValueError(
                f"AUTH_MODE must be 'supabase' when APP_ENV={self.app_env}: a public deployment "
                "may not use the X-Demo-User selector as authentication."
            )
        if self.auth_mode == "supabase":
            if not self.supabase_url:
                raise ValueError("AUTH_MODE=supabase requires SUPABASE_URL")
            if self.app_env in ("demo", "production") and not self.supabase_url.startswith(
                "https://"
            ):
                raise ValueError(f"SUPABASE_URL must use https when APP_ENV={self.app_env}")
            if not self.supabase_jwt_audience.strip():
                raise ValueError("SUPABASE_JWT_AUDIENCE must not be empty")
        for pattern in self.redaction_extra_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"REDACTION_EXTRA_PATTERNS has an invalid regex: {exc}") from exc
        if self.llm_fallback_provider == "google" and not (
            self.google_api_key
            and self.google_api_key.get_secret_value().strip()
            and self.llm_fallback_model.strip()
        ):
            raise ValueError(
                "LLM_FALLBACK_PROVIDER=google requires GOOGLE_API_KEY and LLM_FALLBACK_MODEL"
            )
        if self.frontend_base_url and not _ORIGIN.match(self.frontend_base_url.rstrip("/")):
            raise ValueError("FRONTEND_BASE_URL must be an origin like https://app.example.com")
        public = self.app_env in ("demo", "production")
        # The public *demo* holds no uploads (visitors are read-only), so only production needs it.
        if self.app_env == "production" and not (
            self.document_url_signing_key and self.document_url_signing_key.get_secret_value()
        ):
            raise ValueError(
                f"DOCUMENT_URL_SIGNING_KEY is required when APP_ENV={self.app_env} "
                "(document links must not be signed with a per-process random key)"
            )
        if self.storage_backend == "supabase" and not (
            self.supabase_url and self.supabase_service_role_key
        ):
            raise ValueError(
                "STORAGE_BACKEND=supabase requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY"
            )
        if self.zendesk_client_id:
            if not (self.zendesk_client_secret and self.zendesk_redirect_uri):
                raise ValueError(
                    "ZENDESK_CLIENT_ID requires ZENDESK_CLIENT_SECRET and ZENDESK_REDIRECT_URI"
                )
            if not self.integration_encryption_keys:
                raise ValueError(
                    "Zendesk credentials are stored encrypted: set INTEGRATION_ENCRYPTION_KEYS"
                )
            if public and not self.zendesk_redirect_uri.startswith("https://"):
                raise ValueError("ZENDESK_REDIRECT_URI must use https outside development")
        for plan, limits in self.plan_limits.items():
            if any(not isinstance(v, int) or v < 0 for v in limits.values()):
                raise ValueError(f"PLAN_LIMITS[{plan!r}] values must be non-negative integers")
        if "trial" not in self.plan_limits:
            raise ValueError("PLAN_LIMITS must define the 'trial' plan (the default)")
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
        data["llm_fallback_configured"] = bool(self.llm_fallback_provider)
        return data

    @property
    def supabase_issuer(self) -> str:
        """The ``iss`` claim Supabase Auth puts in its access tokens."""
        return f"{self.supabase_url}/auth/v1"

    @property
    def supabase_jwks_url(self) -> str:
        """Public signing keys (asymmetric JWT signing keys) of the Supabase project."""
        return f"{self.supabase_url}/auth/v1/.well-known/jwks.json"

    @property
    def llm_configured(self) -> bool:
        """True when a live Groq analysis could be attempted (key *and* model are set)."""
        key = self.groq_api_key
        return bool(key and key.get_secret_value().strip()) and bool(self.llm_model.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Tests build their own :class:`Settings` instead."""
    return Settings()
