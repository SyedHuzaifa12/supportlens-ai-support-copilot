"""Phase 5 identity and tenancy: permanent accounts, organizations, memberships, invitations.

* ``user_accounts`` - one row per person (a verified Supabase ``sub``) plus a mirror row for every
  development demo user (kept in sync by a trigger, see migration 0004). It is the FK target of
  every "who did this" column (``requested_by``, ``decided_by``, ``actor_user_id``), so tenant audit
  history stays intact when an account is deleted: the row is tombstoned, never removed.
* ``organizations`` - 1:1 with ``tenants`` (``tenant_id`` is the primary key), so every existing
  tenant-scoped table and composite FK is reused unchanged. ``kind`` separates synthetic demo
  tenants from real customer workspaces.
* ``memberships`` - the only source of a permanent user's tenant and role.
* ``invitations`` - single-use, expiring, stored as a SHA-256 hash of the token (never the token).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    false,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import (
    AccountStatus,
    MembershipStatus,
    OrganizationKind,
    OrganizationStatus,
    OrgRole,
)
from app.db.base import Base, check_in, created_at_column, uuid_pk


class UserAccount(Base):
    __tablename__ = "user_accounts"
    __table_args__ = (
        CheckConstraint(check_in("status", AccountStatus), name="status"),
        # a deleted account holds no personal data
        CheckConstraint(
            "status <> 'deleted' OR (email IS NULL AND display_name IS NULL)",
            name="deleted_has_no_personal_data",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    #: Verified Supabase ``sub``. NULL for mirrored development demo users.
    auth_subject: Mapped[str | None] = mapped_column(String(128), unique=True)
    email: Mapped[str | None] = mapped_column(String(320))
    display_name: Mapped[str | None] = mapped_column(String(150))
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=AccountStatus.ACTIVE.value, server_default="active"
    )
    is_demo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = created_at_column()
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Organization(Base):
    __tablename__ = "organizations"
    __table_args__ = (
        CheckConstraint(check_in("kind", OrganizationKind), name="kind"),
        CheckConstraint(check_in("status", OrganizationStatus), name="status"),
        CheckConstraint(
            "data_retention_days IS NULL OR data_retention_days BETWEEN 30 AND 3650",
            name="retention_bounds",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), primary_key=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=OrganizationStatus.ACTIVE.value, server_default="active"
    )
    #: Plan name; entitlements come from server configuration (``app.services.usage_service``).
    plan: Mapped[str] = mapped_column(String(30), nullable=False, server_default="trial")
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    #: Declared retention for organization content (informational until enforced; docs/21).
    data_retention_days: Mapped[int | None] = mapped_column(Integer)
    settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Membership(Base):
    __tablename__ = "memberships"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_account_id", name="uq_memberships_tenant_user"),
        UniqueConstraint("tenant_id", "id", name="uq_memberships_tenant_id_id"),
        CheckConstraint(check_in("role", OrgRole), name="role"),
        CheckConstraint(check_in("status", MembershipStatus), name="status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    user_account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user_accounts.id"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=MembershipStatus.ACTIVE.value, server_default="active"
    )
    invited_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Invitation(Base):
    __tablename__ = "invitations"
    __table_args__ = (
        CheckConstraint(check_in("role", OrgRole), name="role"),
        CheckConstraint(
            "NOT (accepted_at IS NOT NULL AND revoked_at IS NOT NULL)", name="single_outcome"
        ),
        CheckConstraint("expires_at > created_at", name="expiry_after_creation"),
        Index("ix_invitations_tenant_created", "tenant_id", text("created_at DESC")),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    #: Lower-cased address the invitation is bound to (must equal the accepting account's email).
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    #: SHA-256 hex of the one-time token; the token itself is shown once and never stored.
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    invited_by: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user_accounts.id"), nullable=False
    )
    created_at: Mapped[datetime] = created_at_column()
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    accepted_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OrganizationDeletion(Base):
    """Platform record that an organization was erased (no FK: the tenant no longer exists)."""

    __tablename__ = "organization_deletions"

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    deleted_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    row_counts: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = created_at_column()
