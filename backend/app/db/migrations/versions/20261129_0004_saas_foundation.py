"""SaaS foundation: accounts, organizations, memberships, tenant-owned content, jobs, usage, Zendesk

Phase 5 (docs/18_SAAS_MVP_ROADMAP.md). Adds:

* ``user_accounts`` - permanent accounts (verified Supabase ``sub``) and a mirror row per development
  demo user (trigger ``demo_users_mirror_account``). ``analysis_runs.requested_by``,
  ``proposed_actions.decided_by`` and ``audit_events.actor_user_id`` now reference it (backfilled from
  ``demo_users`` first, so every existing value stays valid).
* ``organizations`` (1:1 with ``tenants``; existing tenants backfilled as ``kind='demo'``),
  ``memberships``, ``invitations``, ``organization_deletions``.
* Tenant-owned content: ``tickets.source/external_id/connection_id/updated_at``, ``ticket_messages``,
  upload columns on ``knowledge_documents`` + ``document_objects``; ingestion status ``processing``.
* ``background_jobs`` (``SKIP LOCKED`` queue), ``run_events``, ``worker_heartbeats``.
* ``usage_records`` (append-only trigger) and ``rate_limit_counters``.
* ``integration_connections``, ``oauth_states``, ``webhook_deliveries``, ``integration_writes``.
* Organization erasure (docs/18 C-4): the append-only triggers of ``audit_events`` and
  ``usage_records`` allow ``DELETE`` only inside a transaction that set
  ``supportlens.purge_tenant`` to exactly that row's tenant (``SET LOCAL``). UPDATE and TRUNCATE stay
  forbidden.

Downgrade removes everything added here. It refuses to run while permanent (non-demo) accounts exist,
because their ids could not be re-pointed at ``demo_users``.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-29
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ACTOR_FKS = (
    ("analysis_runs", "requested_by"),
    ("proposed_actions", "decided_by"),
    ("audit_events", "actor_user_id"),
)
_JSONB = postgresql.JSONB(astext_type=sa.Text())


def _ts(name: str, nullable: bool = True, **kw: object) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable, **kw)  # type: ignore[arg-type]


def upgrade() -> None:
    # ---- accounts ------------------------------------------------------------------------
    op.create_table(
        "user_accounts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("auth_subject", sa.String(length=128), nullable=True),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("display_name", sa.String(length=150), nullable=True),
        sa.Column("status", sa.String(length=20), server_default="active", nullable=False),
        sa.Column("is_demo", sa.Boolean(), server_default=sa.false(), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("last_seen_at"),
        _ts("deleted_at"),
        sa.CheckConstraint("status IN ('active', 'deleted')", name=op.f("ck_user_accounts_status")),
        sa.CheckConstraint(
            "status <> 'deleted' OR (email IS NULL AND display_name IS NULL)",
            name=op.f("ck_user_accounts_deleted_has_no_personal_data"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_accounts")),
        sa.UniqueConstraint("auth_subject", name=op.f("uq_user_accounts_auth_subject")),
    )
    op.execute(
        """
        INSERT INTO user_accounts (id, email, display_name, status, is_demo, created_at)
        SELECT id, email, display_name, 'active', true, now() FROM demo_users
        """
    )
    op.execute(
        """
        CREATE FUNCTION demo_users_mirror_account() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            INSERT INTO user_accounts (id, email, display_name, status, is_demo, created_at)
            VALUES (NEW.id, NEW.email, NEW.display_name, 'active', true, now())
            ON CONFLICT (id) DO UPDATE
                SET email = EXCLUDED.email, display_name = EXCLUDED.display_name;
            RETURN NEW;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER demo_users_mirror_account
        AFTER INSERT OR UPDATE ON demo_users
        FOR EACH ROW EXECUTE FUNCTION demo_users_mirror_account()
        """
    )
    for table, column in _ACTOR_FKS:
        op.drop_constraint(op.f(f"fk_{table}_{column}_demo_users"), table, type_="foreignkey")
        op.create_foreign_key(
            op.f(f"fk_{table}_{column}_user_accounts"), table, "user_accounts", [column], ["id"]
        )

    # ---- organizations -------------------------------------------------------------------
    op.create_table(
        "organizations",
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="active", nullable=False),
        sa.Column("plan", sa.String(length=30), server_default="trial", nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=True),
        sa.Column("data_retention_days", sa.Integer(), nullable=True),
        sa.Column("settings", _JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("updated_at"),
        sa.CheckConstraint("kind IN ('demo', 'customer')", name=op.f("ck_organizations_kind")),
        sa.CheckConstraint(
            "status IN ('active', 'suspended')", name=op.f("ck_organizations_status")
        ),
        sa.CheckConstraint(
            "data_retention_days IS NULL OR data_retention_days BETWEEN 30 AND 3650",
            name=op.f("ck_organizations_retention_bounds"),
        ),
        sa.ForeignKeyConstraint(
            ["created_by"], ["user_accounts.id"],
            name=op.f("fk_organizations_created_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_organizations_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("tenant_id", name=op.f("pk_organizations")),
    )
    op.execute(
        "INSERT INTO organizations (tenant_id, kind, status, plan) "
        "SELECT id, 'demo', 'active', 'demo' FROM tenants"
    )
    op.create_table(
        "memberships",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("user_account_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="active", nullable=False),
        sa.Column("invited_by", sa.Uuid(), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("updated_at"),
        sa.CheckConstraint(
            "role IN ('owner', 'admin', 'agent', 'viewer')", name=op.f("ck_memberships_role")
        ),
        sa.CheckConstraint(
            "status IN ('active', 'disabled')", name=op.f("ck_memberships_status")
        ),
        sa.ForeignKeyConstraint(
            ["invited_by"], ["user_accounts.id"],
            name=op.f("fk_memberships_invited_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_memberships_tenant_id_tenants")
        ),
        sa.ForeignKeyConstraint(
            ["user_account_id"], ["user_accounts.id"],
            name=op.f("fk_memberships_user_account_id_user_accounts"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memberships")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_memberships_tenant_id_id"),
        sa.UniqueConstraint("tenant_id", "user_account_id", name="uq_memberships_tenant_user"),
    )
    op.create_index(op.f("ix_memberships_tenant_id"), "memberships", ["tenant_id"])
    op.create_index(op.f("ix_memberships_user_account_id"), "memberships", ["user_account_id"])
    op.create_table(
        "invitations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("invited_by", sa.Uuid(), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("expires_at", False),
        _ts("accepted_at"),
        sa.Column("accepted_by", sa.Uuid(), nullable=True),
        _ts("revoked_at"),
        sa.CheckConstraint(
            "role IN ('owner', 'admin', 'agent', 'viewer')", name=op.f("ck_invitations_role")
        ),
        sa.CheckConstraint(
            "NOT (accepted_at IS NOT NULL AND revoked_at IS NOT NULL)",
            name=op.f("ck_invitations_single_outcome"),
        ),
        sa.CheckConstraint(
            "expires_at > created_at", name=op.f("ck_invitations_expiry_after_creation")
        ),
        sa.ForeignKeyConstraint(
            ["accepted_by"], ["user_accounts.id"],
            name=op.f("fk_invitations_accepted_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["invited_by"], ["user_accounts.id"],
            name=op.f("fk_invitations_invited_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_invitations_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_invitations")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_invitations_token_hash")),
    )
    op.create_index(
        "ix_invitations_tenant_created", "invitations", ["tenant_id", sa.text("created_at DESC")]
    )
    op.create_table(
        "organization_deletions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("deleted_by", sa.Uuid(), nullable=True),
        sa.Column("row_counts", _JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_organization_deletions")),
    )

    # ---- integrations (before tickets, which reference them) ---------------------------------
    op.create_table(
        "integration_connections",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=20), nullable=False),
        sa.Column("subdomain", sa.String(length=63), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("scopes", sa.String(length=300), server_default="", nullable=False),
        sa.Column("access_token_enc", sa.Text(), nullable=True),
        sa.Column("refresh_token_enc", sa.Text(), nullable=True),
        _ts("token_expires_at"),
        sa.Column("webhook_secret_enc", sa.Text(), nullable=True),
        sa.Column("sync_cursor", sa.Text(), nullable=True),
        _ts("last_sync_at"),
        sa.Column("last_sync_status", sa.String(length=20), nullable=True),
        sa.Column("last_error_code", sa.String(length=80), nullable=True),
        sa.Column("last_error_message", sa.Text(), nullable=True),
        sa.Column("tickets_synced", sa.Integer(), server_default="0", nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("updated_at"),
        _ts("connected_at"),
        _ts("disconnected_at"),
        sa.CheckConstraint("provider IN ('zendesk')", name=op.f("ck_integration_connections_provider")),
        sa.CheckConstraint(
            "status IN ('pending', 'connected', 'error', 'disconnected')",
            name=op.f("ck_integration_connections_status"),
        ),
        sa.CheckConstraint(
            "status <> 'disconnected' OR (access_token_enc IS NULL AND refresh_token_enc IS NULL)",
            name=op.f("ck_integration_connections_disconnected_has_no_credentials"),
        ),
        sa.ForeignKeyConstraint(
            ["created_by"], ["user_accounts.id"],
            name=op.f("fk_integration_connections_created_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_integration_connections_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_integration_connections")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_integration_connections_tenant_id_id"),
    )
    op.create_index(
        op.f("ix_integration_connections_tenant_id"), "integration_connections", ["tenant_id"]
    )
    op.create_index(
        "uq_integration_connections_live", "integration_connections", ["tenant_id", "provider"],
        unique=True, postgresql_where=sa.text("status <> 'disconnected'"),
    )
    op.create_table(
        "oauth_states",
        sa.Column("state_hash", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("user_account_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=20), nullable=False),
        sa.Column("subdomain", sa.String(length=63), nullable=False),
        sa.Column("code_verifier_enc", sa.Text(), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("expires_at", False),
        _ts("consumed_at"),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_oauth_states_tenant_id_tenants")
        ),
        sa.ForeignKeyConstraint(
            ["user_account_id"], ["user_accounts.id"],
            name=op.f("fk_oauth_states_user_account_id_user_accounts"),
        ),
        sa.PrimaryKeyConstraint("state_hash", name=op.f("pk_oauth_states")),
    )
    op.create_table(
        "webhook_deliveries",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("connection_id", sa.Uuid(), nullable=False),
        sa.Column("delivery_id", sa.String(length=200), nullable=False),
        _ts("received_at", False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["tenant_id", "connection_id"],
            ["integration_connections.tenant_id", "integration_connections.id"],
            name="fk_webhook_deliveries_tenant_connection",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_webhook_deliveries_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_webhook_deliveries")),
        sa.UniqueConstraint(
            "connection_id", "delivery_id", name="uq_webhook_deliveries_delivery"
        ),
    )

    # ---- tickets and conversations -------------------------------------------------------
    op.add_column(
        "tickets", sa.Column("source", sa.String(length=20), server_default="seed", nullable=False)
    )
    op.add_column("tickets", sa.Column("external_id", sa.String(length=100), nullable=True))
    op.add_column("tickets", sa.Column("connection_id", sa.Uuid(), nullable=True))
    op.add_column("tickets", _ts("updated_at"))
    op.create_check_constraint(
        op.f("ck_tickets_source"), "tickets", "source IN ('seed', 'manual', 'csv', 'zendesk')"
    )
    op.create_index(
        "uq_tickets_tenant_source_external", "tickets", ["tenant_id", "source", "external_id"],
        unique=True, postgresql_where=sa.text("external_id IS NOT NULL"),
    )
    op.create_foreign_key(
        "fk_tickets_tenant_connection", "tickets", "integration_connections",
        ["tenant_id", "connection_id"], ["tenant_id", "id"],
    )
    op.create_table(
        "ticket_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("ticket_id", sa.Uuid(), nullable=False),
        sa.Column("author_type", sa.String(length=20), nullable=False),
        sa.Column("author_name", sa.String(length=150), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("is_internal", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("external_id", sa.String(length=100), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "author_type IN ('customer', 'agent', 'system')",
            name=op.f("ck_ticket_messages_author_type"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "ticket_id"], ["tickets.tenant_id", "tickets.id"],
            name="fk_ticket_messages_tenant_ticket", ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_ticket_messages_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ticket_messages")),
    )
    op.create_index(
        "ix_ticket_messages_ticket", "ticket_messages", ["tenant_id", "ticket_id", "created_at"]
    )
    op.create_index(
        "uq_ticket_messages_external", "ticket_messages",
        ["tenant_id", "ticket_id", "external_id"],
        unique=True, postgresql_where=sa.text("external_id IS NOT NULL"),
    )

    # ---- knowledge uploads -------------------------------------------------------------------
    op.drop_constraint(
        op.f("ck_knowledge_documents_ingestion_status"), "knowledge_documents", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_knowledge_documents_ingestion_status"),
        "knowledge_documents",
        "ingestion_status IN ('pending', 'processing', 'ingested', 'failed', 'skipped_duplicate')",
    )
    for column in (
        sa.Column("original_filename", sa.String(length=255), nullable=True),
        sa.Column("mime_type", sa.String(length=100), nullable=True),
        sa.Column("size_bytes", sa.Integer(), nullable=True),
        sa.Column("uploaded_by", sa.Uuid(), nullable=True),
        sa.Column("storage_backend", sa.String(length=20), nullable=True),
        sa.Column("storage_key", sa.String(length=300), nullable=True),
    ):
        op.add_column("knowledge_documents", column)
    op.create_foreign_key(
        op.f("fk_knowledge_documents_uploaded_by_user_accounts"), "knowledge_documents",
        "user_accounts", ["uploaded_by"], ["id"],
    )
    op.create_unique_constraint(
        "uq_knowledge_documents_tenant_id_id", "knowledge_documents", ["tenant_id", "id"]
    )
    op.create_check_constraint(
        op.f("ck_knowledge_documents_uploads_are_tenant_owned"),
        "knowledge_documents",
        "storage_key IS NULL OR (tenant_id IS NOT NULL AND storage_backend IS NOT NULL)",
    )
    op.create_table(
        "document_objects",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.LargeBinary(), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        sa.CheckConstraint("size_bytes >= 0", name=op.f("ck_document_objects_size_non_negative")),
        sa.ForeignKeyConstraint(
            ["tenant_id", "document_id"],
            ["knowledge_documents.tenant_id", "knowledge_documents.id"],
            name="fk_document_objects_tenant_document", ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_document_objects_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("document_id", name=op.f("pk_document_objects")),
    )

    # ---- jobs ------------------------------------------------------------------------------
    op.create_table(
        "background_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("ticket_id", sa.Uuid(), nullable=True),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("document_id", sa.Uuid(), nullable=True),
        sa.Column("connection_id", sa.Uuid(), nullable=True),
        sa.Column("requested_by", sa.Uuid(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=120), nullable=True),
        sa.Column("payload", _JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        _ts("run_after", False, server_default=sa.func.now()),
        sa.Column("locked_by", sa.String(length=100), nullable=True),
        _ts("locked_at"),
        _ts("heartbeat_at"),
        _ts("cancel_requested_at"),
        sa.Column("last_error_code", sa.String(length=80), nullable=True),
        sa.Column("last_error_message", sa.Text(), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("updated_at"),
        _ts("finished_at"),
        sa.CheckConstraint(
            "kind IN ('analysis', 'document_ingest', 'zendesk_sync')",
            name=op.f("ck_background_jobs_kind"),
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'dead', 'cancelled')",
            name=op.f("ck_background_jobs_status"),
        ),
        sa.CheckConstraint(
            "attempts >= 0 AND max_attempts >= 1", name=op.f("ck_background_jobs_attempt_bounds")
        ),
        sa.CheckConstraint(
            "kind <> 'analysis' OR (ticket_id IS NOT NULL AND run_id IS NOT NULL)",
            name=op.f("ck_background_jobs_analysis_has_ticket_and_run"),
        ),
        sa.ForeignKeyConstraint(
            ["requested_by"], ["user_accounts.id"],
            name=op.f("fk_background_jobs_requested_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "run_id"], ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_background_jobs_tenant_run",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "ticket_id"], ["tickets.tenant_id", "tickets.id"],
            name="fk_background_jobs_tenant_ticket",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_background_jobs_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_background_jobs")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_background_jobs_tenant_id_id"),
    )
    op.create_index(
        "uq_background_jobs_idempotency", "background_jobs", ["tenant_id", "idempotency_key"],
        unique=True, postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.create_index(
        "uq_background_jobs_active_analysis", "background_jobs", ["tenant_id", "ticket_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'analysis' AND status IN ('queued', 'running')"),
    )
    op.create_index(
        "ix_background_jobs_claim", "background_jobs", ["run_after", "created_at"],
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_background_jobs_tenant_created", "background_jobs",
        ["tenant_id", sa.text("created_at DESC")],
    )
    op.create_table(
        "run_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("attempt", sa.Integer(), server_default="1", nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("node", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        sa.CheckConstraint("seq >= 0", name=op.f("ck_run_events_seq_non_negative")),
        sa.ForeignKeyConstraint(
            ["tenant_id", "run_id"], ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_run_events_tenant_run",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_run_events_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_run_events")),
        sa.UniqueConstraint("run_id", "attempt", "seq", name="uq_run_events_run_attempt_seq"),
    )
    op.create_index(
        "ix_run_events_run", "run_events", ["tenant_id", "run_id", "attempt", "seq"]
    )
    op.create_table(
        "worker_heartbeats",
        sa.Column("worker_id", sa.String(length=100), nullable=False),
        _ts("started_at", False),
        _ts("last_seen_at", False),
        sa.Column("jobs_processed", sa.Integer(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("worker_id", name=op.f("pk_worker_heartbeats")),
    )

    # ---- usage + rate limits ---------------------------------------------------------------
    op.create_table(
        "usage_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("quantity", sa.Integer(), server_default="1", nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("token_source", sa.String(length=30), nullable=False),
        sa.Column("provider", sa.String(length=40), nullable=True),
        sa.Column("model", sa.String(length=120), nullable=True),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("job_id", sa.Uuid(), nullable=True),
        sa.Column("user_account_id", sa.Uuid(), nullable=True),
        sa.Column("details", _JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        _ts("created_at", False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "kind IN ('analysis', 'llm_tokens', 'embedding', 'integration_sync')",
            name=op.f("ck_usage_records_kind"),
        ),
        sa.CheckConstraint(
            "token_source IN ('provider_reported', 'unavailable', 'not_applicable')",
            name=op.f("ck_usage_records_token_source"),
        ),
        sa.CheckConstraint(
            "quantity >= 0 AND (input_tokens IS NULL OR input_tokens >= 0)"
            " AND (output_tokens IS NULL OR output_tokens >= 0)",
            name=op.f("ck_usage_records_non_negative"),
        ),
        sa.CheckConstraint(
            "token_source = 'provider_reported' OR (input_tokens IS NULL AND output_tokens IS NULL)",
            name=op.f("ck_usage_records_tokens_only_when_reported"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "run_id"], ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_usage_records_tenant_run",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_usage_records_tenant_id_tenants")
        ),
        sa.ForeignKeyConstraint(
            ["user_account_id"], ["user_accounts.id"],
            name=op.f("fk_usage_records_user_account_id_user_accounts"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_usage_records")),
    )
    op.create_index(
        "ix_usage_records_tenant_created", "usage_records", ["tenant_id", sa.text("created_at DESC")]
    )
    op.create_index("ix_usage_records_created", "usage_records", ["created_at"])
    op.create_table(
        "rate_limit_counters",
        sa.Column("bucket_key", sa.String(length=200), nullable=False),
        _ts("window_start", False),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("bucket_key", "window_start", name=op.f("pk_rate_limit_counters")),
    )

    # ---- approved integration writes ----------------------------------------------------------
    op.create_table(
        "integration_writes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("connection_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=40), nullable=False),
        sa.Column("external_ticket_id", sa.String(length=100), nullable=False),
        sa.Column("idempotency_key", sa.String(length=120), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("requested_by", sa.Uuid(), nullable=True),
        sa.Column("error_code", sa.String(length=80), nullable=True),
        _ts("created_at", False, server_default=sa.func.now()),
        _ts("completed_at"),
        sa.CheckConstraint(
            "kind IN ('zendesk_internal_note')", name=op.f("ck_integration_writes_kind")
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'succeeded', 'failed', 'unknown')",
            name=op.f("ck_integration_writes_status"),
        ),
        sa.ForeignKeyConstraint(
            ["requested_by"], ["user_accounts.id"],
            name=op.f("fk_integration_writes_requested_by_user_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "connection_id"],
            ["integration_connections.tenant_id", "integration_connections.id"],
            name="fk_integration_writes_tenant_connection",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "run_id"], ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_integration_writes_tenant_run",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name=op.f("fk_integration_writes_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_integration_writes")),
        sa.UniqueConstraint("tenant_id", "idempotency_key", name="uq_integration_writes_key"),
        sa.UniqueConstraint("tenant_id", "run_id", "kind", name="uq_integration_writes_run_kind"),
    )

    # ---- append-only guards with an explicit, transaction-scoped tenant-erasure exception ------
    op.execute(
        """
        CREATE OR REPLACE FUNCTION audit_events_reject_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'DELETE'
               AND current_setting('supportlens.purge_tenant', true) = OLD.tenant_id::text THEN
                RETURN OLD;  -- organization erasure (docs/18 C-4), set with SET LOCAL only
            END IF;
            RAISE EXCEPTION 'audit_events is append-only: % is not permitted', TG_OP
                USING ERRCODE = 'restrict_violation';
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE FUNCTION usage_records_reject_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'DELETE'
               AND current_setting('supportlens.purge_tenant', true) = OLD.tenant_id::text THEN
                RETURN OLD;
            END IF;
            RAISE EXCEPTION 'usage_records is append-only: % is not permitted', TG_OP
                USING ERRCODE = 'restrict_violation';
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER usage_records_no_update_delete
        BEFORE UPDATE OR DELETE ON usage_records
        FOR EACH ROW EXECUTE FUNCTION usage_records_reject_mutation()
        """
    )
    op.execute(
        """
        CREATE TRIGGER usage_records_no_truncate
        BEFORE TRUNCATE ON usage_records
        FOR EACH STATEMENT EXECUTE FUNCTION usage_records_reject_mutation()
        """
    )


def downgrade() -> None:
    bind = op.get_bind()
    permanent = bind.execute(sa.text("SELECT count(*) FROM user_accounts WHERE NOT is_demo")).scalar()
    if permanent:
        raise RuntimeError(
            "Refusing to downgrade below 0004: permanent (non-demo) accounts exist and their ids "
            "cannot be re-pointed at demo_users. Export and delete customer organizations and "
            "accounts first."
        )
    op.execute("DROP TRIGGER IF EXISTS usage_records_no_truncate ON usage_records")
    op.execute("DROP TRIGGER IF EXISTS usage_records_no_update_delete ON usage_records")
    op.execute("DROP FUNCTION IF EXISTS usage_records_reject_mutation()")
    op.execute(
        """
        CREATE OR REPLACE FUNCTION audit_events_reject_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'audit_events is append-only: % is not permitted', TG_OP
                USING ERRCODE = 'restrict_violation';
        END;
        $$
        """
    )
    op.drop_table("integration_writes")
    op.drop_table("rate_limit_counters")
    op.drop_index("ix_usage_records_created", table_name="usage_records")
    op.drop_index("ix_usage_records_tenant_created", table_name="usage_records")
    op.drop_table("usage_records")
    op.drop_table("worker_heartbeats")
    op.drop_index("ix_run_events_run", table_name="run_events")
    op.drop_table("run_events")
    for name in (
        "ix_background_jobs_tenant_created",
        "ix_background_jobs_claim",
        "uq_background_jobs_active_analysis",
        "uq_background_jobs_idempotency",
    ):
        op.drop_index(name, table_name="background_jobs")
    op.drop_table("background_jobs")

    op.drop_table("document_objects")
    op.drop_constraint(
        op.f("ck_knowledge_documents_uploads_are_tenant_owned"), "knowledge_documents", type_="check"
    )
    op.drop_constraint("uq_knowledge_documents_tenant_id_id", "knowledge_documents", type_="unique")
    op.drop_constraint(
        op.f("fk_knowledge_documents_uploaded_by_user_accounts"), "knowledge_documents",
        type_="foreignkey",
    )
    for column in (
        "storage_key", "storage_backend", "uploaded_by", "size_bytes", "mime_type",
        "original_filename",
    ):
        op.drop_column("knowledge_documents", column)
    op.execute("UPDATE knowledge_documents SET ingestion_status = 'pending' "
               "WHERE ingestion_status = 'processing'")
    op.drop_constraint(
        op.f("ck_knowledge_documents_ingestion_status"), "knowledge_documents", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_knowledge_documents_ingestion_status"),
        "knowledge_documents",
        "ingestion_status IN ('pending', 'ingested', 'failed', 'skipped_duplicate')",
    )

    op.drop_index("uq_ticket_messages_external", table_name="ticket_messages")
    op.drop_index("ix_ticket_messages_ticket", table_name="ticket_messages")
    op.drop_table("ticket_messages")
    op.drop_constraint("fk_tickets_tenant_connection", "tickets", type_="foreignkey")
    op.drop_index("uq_tickets_tenant_source_external", table_name="tickets")
    op.drop_constraint(op.f("ck_tickets_source"), "tickets", type_="check")
    for column in ("updated_at", "connection_id", "external_id", "source"):
        op.drop_column("tickets", column)

    op.drop_table("webhook_deliveries")
    op.drop_table("oauth_states")
    op.drop_index("uq_integration_connections_live", table_name="integration_connections")
    op.drop_index(op.f("ix_integration_connections_tenant_id"), table_name="integration_connections")
    op.drop_table("integration_connections")

    op.drop_table("organization_deletions")
    op.drop_index("ix_invitations_tenant_created", table_name="invitations")
    op.drop_table("invitations")
    op.drop_index(op.f("ix_memberships_user_account_id"), table_name="memberships")
    op.drop_index(op.f("ix_memberships_tenant_id"), table_name="memberships")
    op.drop_table("memberships")
    op.drop_table("organizations")

    for table, column in _ACTOR_FKS:
        op.drop_constraint(op.f(f"fk_{table}_{column}_user_accounts"), table, type_="foreignkey")
        op.create_foreign_key(
            op.f(f"fk_{table}_{column}_demo_users"), table, "demo_users", [column], ["id"]
        )
    op.execute("DROP TRIGGER IF EXISTS demo_users_mirror_account ON demo_users")
    op.execute("DROP FUNCTION IF EXISTS demo_users_mirror_account()")
    op.drop_table("user_accounts")
