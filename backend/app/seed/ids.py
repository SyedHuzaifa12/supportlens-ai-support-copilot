"""Deterministic identifiers for seeded records.

Every seeded row gets a UUIDv5 derived from its natural key. That is what makes seeding
idempotent (re-running targets the same primary keys) and lets tests/evaluation fixtures refer
to seeded records by stable ID without querying first.
"""

from __future__ import annotations

import uuid

#: Fixed namespace for all SupportLens synthetic data. Never change it: doing so would orphan
#: every previously seeded row.
SEED_NAMESPACE = uuid.UUID("5b0b6f0e-3d1c-4c55-9a62-5f1d1c0e7a11")

GLOBAL_SCOPE = "global"


def seed_uuid(kind: str, *parts: str) -> uuid.UUID:
    return uuid.uuid5(SEED_NAMESPACE, "/".join((kind, *parts)))


def tenant_id(slug: str) -> uuid.UUID:
    return seed_uuid("tenant", slug)


def user_id(email: str) -> uuid.UUID:
    return seed_uuid("user", email.lower())


def customer_id(tenant_slug: str, external_ref: str) -> uuid.UUID:
    return seed_uuid("customer", tenant_slug, external_ref)


def integration_id(tenant_slug: str, external_ref: str, integration_key: str) -> uuid.UUID:
    return seed_uuid("integration", tenant_slug, external_ref, integration_key)


def sync_event_id(tenant_slug: str, key: str) -> uuid.UUID:
    return seed_uuid("sync_event", tenant_slug, key)


def app_log_id(tenant_slug: str, key: str) -> uuid.UUID:
    return seed_uuid("app_log", tenant_slug, key)


def release_event_id(key: str) -> uuid.UUID:
    return seed_uuid("release_event", key)


def ticket_id(tenant_slug: str, ticket_ref: str) -> uuid.UUID:
    return seed_uuid("ticket", tenant_slug, ticket_ref)


def document_id(scope: str, source_id: str) -> uuid.UUID:
    """``scope`` is a tenant slug for private documents or ``GLOBAL_SCOPE``."""
    return seed_uuid("document", scope, source_id)
