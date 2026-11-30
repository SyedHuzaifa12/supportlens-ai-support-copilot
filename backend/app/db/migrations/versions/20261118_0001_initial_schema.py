"""initial schema

Creates every table in docs/03_TECHNICAL_SPECIFICATION.md section 3, the pgvector extension,
and the database-level guard rails that back up application code:

* composite ``(tenant_id, parent_id)`` foreign keys, so a child row can never point at a
  parent owned by a different tenant;
* CHECK constraints over every closed vocabulary (incl. the simulated-action allowlist);
* an append-only ``audit_events`` table (UPDATE / DELETE / TRUNCATE rejected by triggers);
* triggers keeping ``document_chunks.tenant_id`` equal to its document's tenant and making a
  document's tenant immutable.

Generated with ``alembic revision --autogenerate`` and then reviewed and extended by hand.

Revision ID: 0001
Revises:
Create Date: 2026-11-18
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table('release_events',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('integration_key', sa.String(length=80), nullable=False),
    sa.Column('product_version', sa.String(length=50), nullable=True),
    sa.Column('release_name', sa.String(length=150), nullable=True),
    sa.Column('summary', sa.Text(), nullable=False),
    sa.Column('occurred_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('visibility', sa.String(length=20), server_default='global', nullable=False),
    sa.CheckConstraint("visibility = 'global'", name=op.f('ck_release_events_visibility_global_only')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_release_events'))
    )
    op.create_index('ix_release_events_lookup', 'release_events', ['integration_key', sa.literal_column('occurred_at DESC')], unique=False)
    op.create_table('tenants',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('slug', sa.String(length=80), nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_tenants')),
    sa.UniqueConstraint('slug', name=op.f('uq_tenants_slug'))
    )
    op.create_table('customers',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('external_ref', sa.String(length=100), nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('plan', sa.String(length=50), nullable=False),
    sa.Column('product_version', sa.String(length=50), nullable=True),
    sa.Column('status', sa.String(length=30), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('active', 'trial', 'suspended', 'churned')", name=op.f('ck_customers_status')),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_customers_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_customers')),
    sa.UniqueConstraint('tenant_id', 'external_ref', name='uq_customers_tenant_external_ref'),
    sa.UniqueConstraint('tenant_id', 'id', name='uq_customers_tenant_id_id')
    )
    op.create_index(op.f('ix_customers_tenant_id'), 'customers', ['tenant_id'], unique=False)
    op.create_table('demo_users',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('email', sa.String(length=255), nullable=False),
    sa.Column('display_name', sa.String(length=150), nullable=False),
    sa.Column('role', sa.String(length=30), nullable=False),
    sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
    sa.CheckConstraint("role IN ('support_agent', 'support_admin')", name=op.f('ck_demo_users_role')),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_demo_users_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_demo_users')),
    sa.UniqueConstraint('email', name=op.f('uq_demo_users_email'))
    )
    op.create_index(op.f('ix_demo_users_tenant_id'), 'demo_users', ['tenant_id'], unique=False)
    op.create_table('knowledge_documents',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=True),
    sa.Column('visibility', sa.String(length=20), nullable=False),
    sa.Column('source_id', sa.String(length=200), nullable=False),
    sa.Column('title', sa.String(length=250), nullable=False),
    sa.Column('document_type', sa.String(length=50), nullable=False),
    sa.Column('integration_key', sa.String(length=80), nullable=True),
    sa.Column('product_version', sa.String(length=50), nullable=True),
    sa.Column('effective_from', sa.DateTime(timezone=True), nullable=True),
    sa.Column('effective_to', sa.DateTime(timezone=True), nullable=True),
    sa.Column('content_hash', sa.String(length=64), nullable=False),
    sa.Column('source_path', sa.Text(), nullable=True),
    sa.Column('status', sa.String(length=20), server_default='active', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("(visibility = 'global' AND tenant_id IS NULL) OR (visibility = 'tenant' AND tenant_id IS NOT NULL)", name=op.f('ck_knowledge_documents_visibility_matches_tenant')),
    sa.CheckConstraint("document_type IN ('runbook', 'policy', 'release_note', 'known_issue', 'faq')", name=op.f('ck_knowledge_documents_document_type')),
    sa.CheckConstraint("status IN ('active', 'superseded', 'archived')", name=op.f('ck_knowledge_documents_status')),
    sa.CheckConstraint("visibility IN ('global', 'tenant')", name=op.f('ck_knowledge_documents_visibility')),
    sa.CheckConstraint('effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from', name=op.f('ck_knowledge_documents_effective_window')),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_knowledge_documents_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_knowledge_documents'))
    )
    op.create_index('ix_knowledge_documents_filter', 'knowledge_documents', ['visibility', 'integration_key', 'document_type'], unique=False)
    op.create_index(op.f('ix_knowledge_documents_tenant_id'), 'knowledge_documents', ['tenant_id'], unique=False)
    op.create_index('uq_knowledge_documents_scope_source_hash', 'knowledge_documents', [sa.literal_column("COALESCE(tenant_id, '00000000-0000-0000-0000-000000000000'::uuid)"), 'source_id', 'content_hash'], unique=True)
    op.create_table('application_logs',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('customer_id', sa.Uuid(), nullable=True),
    sa.Column('integration_key', sa.String(length=80), nullable=True),
    sa.Column('severity', sa.String(length=20), nullable=False),
    sa.Column('error_code', sa.String(length=80), nullable=True),
    sa.Column('message', sa.Text(), nullable=False),
    sa.Column('occurred_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.CheckConstraint("severity IN ('debug', 'info', 'warn', 'error')", name=op.f('ck_application_logs_severity')),
    sa.ForeignKeyConstraint(['tenant_id', 'customer_id'], ['customers.tenant_id', 'customers.id'], name='fk_application_logs_tenant_customer'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_application_logs_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_application_logs'))
    )
    op.create_index('ix_application_logs_lookup', 'application_logs', ['tenant_id', 'customer_id', 'integration_key', sa.literal_column('occurred_at DESC')], unique=False)
    op.create_index(op.f('ix_application_logs_tenant_id'), 'application_logs', ['tenant_id'], unique=False)
    op.create_table('document_chunks',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('document_id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=True),
    sa.Column('chunk_index', sa.Integer(), nullable=False),
    sa.Column('section_path', sa.Text(), nullable=True),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('token_count', sa.Integer(), nullable=True),
    sa.Column('embedding', Vector(384), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('content_hash', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('chunk_index >= 0', name=op.f('ck_document_chunks_chunk_index_non_negative')),
    sa.ForeignKeyConstraint(['document_id'], ['knowledge_documents.id'], name=op.f('fk_document_chunks_document_id_knowledge_documents'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_document_chunks_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_document_chunks')),
    sa.UniqueConstraint('document_id', 'chunk_index', name='uq_document_chunks_document_index')
    )
    op.create_index(op.f('ix_document_chunks_document_id'), 'document_chunks', ['document_id'], unique=False)
    op.create_index(op.f('ix_document_chunks_tenant_id'), 'document_chunks', ['tenant_id'], unique=False)
    op.create_table('integrations',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('customer_id', sa.Uuid(), nullable=False),
    sa.Column('integration_key', sa.String(length=80), nullable=False),
    sa.Column('display_name', sa.String(length=120), nullable=False),
    sa.Column('status', sa.String(length=40), nullable=False),
    sa.Column('last_success_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_attempt_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('config_summary', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.CheckConstraint("status IN ('connected', 'auth_expired', 'rate_limited', 'error')", name=op.f('ck_integrations_status')),
    sa.ForeignKeyConstraint(['tenant_id', 'customer_id'], ['customers.tenant_id', 'customers.id'], name='fk_integrations_tenant_customer'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_integrations_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_integrations')),
    sa.UniqueConstraint('tenant_id', 'customer_id', 'id', name='uq_integrations_tenant_customer_id'),
    sa.UniqueConstraint('tenant_id', 'customer_id', 'integration_key', name='uq_integrations_customer_key')
    )
    op.create_index(op.f('ix_integrations_tenant_id'), 'integrations', ['tenant_id'], unique=False)
    op.create_table('tickets',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('customer_id', sa.Uuid(), nullable=False),
    sa.Column('ticket_ref', sa.String(length=40), nullable=False),
    sa.Column('subject', sa.String(length=250), nullable=False),
    sa.Column('message', sa.Text(), nullable=False),
    sa.Column('integration_key', sa.String(length=80), nullable=True),
    sa.Column('priority', sa.String(length=20), nullable=False),
    sa.Column('status', sa.String(length=30), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint("priority IN ('low', 'normal', 'high', 'urgent')", name=op.f('ck_tickets_priority')),
    sa.CheckConstraint("status IN ('open', 'in_progress', 'resolved', 'escalated')", name=op.f('ck_tickets_status')),
    sa.ForeignKeyConstraint(['tenant_id', 'customer_id'], ['customers.tenant_id', 'customers.id'], name='fk_tickets_tenant_customer'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_tickets_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_tickets')),
    sa.UniqueConstraint('tenant_id', 'id', name='uq_tickets_tenant_id_id'),
    sa.UniqueConstraint('tenant_id', 'ticket_ref', name='uq_tickets_tenant_ticket_ref')
    )
    op.create_index('ix_tickets_inbox', 'tickets', ['tenant_id', 'status', sa.literal_column('created_at DESC')], unique=False)
    op.create_index(op.f('ix_tickets_tenant_id'), 'tickets', ['tenant_id'], unique=False)
    op.create_table('analysis_runs',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('ticket_id', sa.Uuid(), nullable=False),
    sa.Column('requested_by', sa.Uuid(), nullable=True),
    sa.Column('status', sa.String(length=40), nullable=False),
    sa.Column('issue_category', sa.String(length=80), nullable=True),
    sa.Column('input_snapshot', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('result', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('error_code', sa.String(length=80), nullable=True),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('QUEUED', 'RUNNING', 'COMPLETED_AWAITING_REVIEW', 'COMPLETED_NEEDS_ESCALATION', 'FAILED_RETRYABLE', 'FAILED_FINAL')", name=op.f('ck_analysis_runs_status')),
    sa.ForeignKeyConstraint(['requested_by'], ['demo_users.id'], name=op.f('fk_analysis_runs_requested_by_demo_users')),
    sa.ForeignKeyConstraint(['tenant_id', 'ticket_id'], ['tickets.tenant_id', 'tickets.id'], name='fk_analysis_runs_tenant_ticket'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_analysis_runs_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_analysis_runs')),
    sa.UniqueConstraint('tenant_id', 'id', name='uq_analysis_runs_tenant_id_id')
    )
    op.create_index(op.f('ix_analysis_runs_tenant_id'), 'analysis_runs', ['tenant_id'], unique=False)
    op.create_index('ix_analysis_runs_ticket', 'analysis_runs', ['tenant_id', 'ticket_id', sa.literal_column('created_at DESC')], unique=False)
    op.create_table('sync_events',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('customer_id', sa.Uuid(), nullable=False),
    sa.Column('integration_id', sa.Uuid(), nullable=False),
    sa.Column('event_type', sa.String(length=80), nullable=False),
    sa.Column('outcome', sa.String(length=30), nullable=False),
    sa.Column('error_code', sa.String(length=80), nullable=True),
    sa.Column('message', sa.Text(), nullable=True),
    sa.Column('occurred_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.CheckConstraint("outcome IN ('success', 'failure', 'pending')", name=op.f('ck_sync_events_outcome')),
    sa.ForeignKeyConstraint(['tenant_id', 'customer_id', 'integration_id'], ['integrations.tenant_id', 'integrations.customer_id', 'integrations.id'], name='fk_sync_events_tenant_customer_integration'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_sync_events_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_sync_events'))
    )
    op.create_index('ix_sync_events_lookup', 'sync_events', ['tenant_id', 'integration_id', sa.literal_column('occurred_at DESC')], unique=False)
    op.create_index(op.f('ix_sync_events_tenant_id'), 'sync_events', ['tenant_id'], unique=False)
    op.create_table('proposed_actions',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('analysis_run_id', sa.Uuid(), nullable=False),
    sa.Column('action_type', sa.String(length=80), nullable=False),
    sa.Column('parameters', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('rationale', sa.Text(), nullable=False),
    sa.Column('risk_level', sa.String(length=20), nullable=False),
    sa.Column('approval_status', sa.String(length=30), server_default='pending', nullable=False),
    sa.Column('idempotency_key', sa.String(length=150), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("action_type IN ('schedule_sync_retry', 'create_escalation')", name=op.f('ck_proposed_actions_action_type_allowlisted')),
    sa.CheckConstraint("approval_status IN ('pending', 'approved', 'rejected', 'executed', 'failed')", name=op.f('ck_proposed_actions_approval_status')),
    sa.CheckConstraint("risk_level IN ('low', 'medium', 'high')", name=op.f('ck_proposed_actions_risk_level')),
    sa.ForeignKeyConstraint(['tenant_id', 'analysis_run_id'], ['analysis_runs.tenant_id', 'analysis_runs.id'], name='fk_proposed_actions_tenant_run'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_proposed_actions_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_proposed_actions')),
    sa.UniqueConstraint('idempotency_key', name='uq_proposed_actions_idempotency_key'),
    sa.UniqueConstraint('tenant_id', 'id', name='uq_proposed_actions_tenant_id_id')
    )
    op.create_index('ix_proposed_actions_run', 'proposed_actions', ['tenant_id', 'analysis_run_id'], unique=False)
    op.create_index(op.f('ix_proposed_actions_tenant_id'), 'proposed_actions', ['tenant_id'], unique=False)
    op.create_table('audit_events',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('tenant_id', sa.Uuid(), nullable=False),
    sa.Column('actor_user_id', sa.Uuid(), nullable=True),
    sa.Column('analysis_run_id', sa.Uuid(), nullable=True),
    sa.Column('action_id', sa.Uuid(), nullable=True),
    sa.Column('event_type', sa.String(length=80), nullable=False),
    sa.Column('event_payload', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['actor_user_id'], ['demo_users.id'], name=op.f('fk_audit_events_actor_user_id_demo_users')),
    sa.ForeignKeyConstraint(['tenant_id', 'action_id'], ['proposed_actions.tenant_id', 'proposed_actions.id'], name='fk_audit_events_tenant_action'),
    sa.ForeignKeyConstraint(['tenant_id', 'analysis_run_id'], ['analysis_runs.tenant_id', 'analysis_runs.id'], name='fk_audit_events_tenant_run'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_audit_events_tenant_id_tenants')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_audit_events'))
    )
    op.create_index('ix_audit_events_run', 'audit_events', ['tenant_id', 'analysis_run_id', 'created_at'], unique=False)
    op.create_index(op.f('ix_audit_events_tenant_id'), 'audit_events', ['tenant_id'], unique=False)

    _create_guard_triggers()


def _create_guard_triggers() -> None:
    # --- audit_events: append-only -------------------------------------------------------
    op.execute(
        """
        CREATE FUNCTION audit_events_reject_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'audit_events is append-only: % is not permitted', TG_OP
                USING ERRCODE = 'restrict_violation';
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER audit_events_no_update_delete
        BEFORE UPDATE OR DELETE ON audit_events
        FOR EACH ROW EXECUTE FUNCTION audit_events_reject_mutation()
        """
    )
    op.execute(
        """
        CREATE TRIGGER audit_events_no_truncate
        BEFORE TRUNCATE ON audit_events
        FOR EACH STATEMENT EXECUTE FUNCTION audit_events_reject_mutation()
        """
    )

    # --- document_chunks.tenant_id must equal the parent document's tenant_id (NULL=global) -
    op.execute(
        """
        CREATE FUNCTION document_chunks_enforce_tenant() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            doc_tenant uuid;
        BEGIN
            SELECT tenant_id INTO doc_tenant FROM knowledge_documents WHERE id = NEW.document_id;
            IF NOT FOUND THEN
                RETURN NEW;  -- the foreign key reports the missing parent
            END IF;
            IF NEW.tenant_id IS DISTINCT FROM doc_tenant THEN
                RAISE EXCEPTION
                    'document_chunks.tenant_id (%) must equal its document tenant_id (%)',
                    NEW.tenant_id, doc_tenant
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER document_chunks_tenant_matches_document
        BEFORE INSERT OR UPDATE OF tenant_id, document_id ON document_chunks
        FOR EACH ROW EXECUTE FUNCTION document_chunks_enforce_tenant()
        """
    )

    # --- a document's tenant ownership never changes -------------------------------------
    op.execute(
        """
        CREATE FUNCTION knowledge_documents_tenant_immutable() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
               OR NEW.visibility IS DISTINCT FROM OLD.visibility THEN
                RAISE EXCEPTION 'knowledge_documents tenant ownership/visibility is immutable'
                    USING ERRCODE = 'restrict_violation';
            END IF;
            RETURN NEW;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER knowledge_documents_tenant_immutable
        BEFORE UPDATE OF tenant_id, visibility ON knowledge_documents
        FOR EACH ROW EXECUTE FUNCTION knowledge_documents_tenant_immutable()
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS knowledge_documents_tenant_immutable ON knowledge_documents")
    op.execute("DROP FUNCTION IF EXISTS knowledge_documents_tenant_immutable()")
    op.execute("DROP TRIGGER IF EXISTS document_chunks_tenant_matches_document ON document_chunks")
    op.execute("DROP FUNCTION IF EXISTS document_chunks_enforce_tenant()")
    op.execute("DROP TRIGGER IF EXISTS audit_events_no_truncate ON audit_events")
    op.execute("DROP TRIGGER IF EXISTS audit_events_no_update_delete ON audit_events")
    op.execute("DROP FUNCTION IF EXISTS audit_events_reject_mutation()")

    op.drop_index(op.f('ix_audit_events_tenant_id'), table_name='audit_events')
    op.drop_index('ix_audit_events_run', table_name='audit_events')
    op.drop_table('audit_events')
    op.drop_index(op.f('ix_proposed_actions_tenant_id'), table_name='proposed_actions')
    op.drop_index('ix_proposed_actions_run', table_name='proposed_actions')
    op.drop_table('proposed_actions')
    op.drop_index(op.f('ix_sync_events_tenant_id'), table_name='sync_events')
    op.drop_index('ix_sync_events_lookup', table_name='sync_events')
    op.drop_table('sync_events')
    op.drop_index('ix_analysis_runs_ticket', table_name='analysis_runs')
    op.drop_index(op.f('ix_analysis_runs_tenant_id'), table_name='analysis_runs')
    op.drop_table('analysis_runs')
    op.drop_index(op.f('ix_tickets_tenant_id'), table_name='tickets')
    op.drop_index('ix_tickets_inbox', table_name='tickets')
    op.drop_table('tickets')
    op.drop_index(op.f('ix_integrations_tenant_id'), table_name='integrations')
    op.drop_table('integrations')
    op.drop_index(op.f('ix_document_chunks_tenant_id'), table_name='document_chunks')
    op.drop_index(op.f('ix_document_chunks_document_id'), table_name='document_chunks')
    op.drop_table('document_chunks')
    op.drop_index(op.f('ix_application_logs_tenant_id'), table_name='application_logs')
    op.drop_index('ix_application_logs_lookup', table_name='application_logs')
    op.drop_table('application_logs')
    op.drop_index('uq_knowledge_documents_scope_source_hash', table_name='knowledge_documents')
    op.drop_index(op.f('ix_knowledge_documents_tenant_id'), table_name='knowledge_documents')
    op.drop_index('ix_knowledge_documents_filter', table_name='knowledge_documents')
    op.drop_table('knowledge_documents')
    op.drop_index(op.f('ix_demo_users_tenant_id'), table_name='demo_users')
    op.drop_table('demo_users')
    op.drop_index(op.f('ix_customers_tenant_id'), table_name='customers')
    op.drop_table('customers')
    op.drop_table('tenants')
    op.drop_index('ix_release_events_lookup', table_name='release_events')
    op.drop_table('release_events')

    op.execute("DROP EXTENSION IF EXISTS vector")
