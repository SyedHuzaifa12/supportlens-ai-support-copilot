"""Idempotent loader for the synthetic dataset.

Design:

* Every row has a deterministic UUIDv5 (see :mod:`app.seed.ids`) and is written with
  ``INSERT ... ON CONFLICT (id) DO UPDATE``. Re-running therefore converges on exactly the
  content of the seed files: no duplicates, and edits to a seed file are applied in place.
* The seeder is a privileged, system-level bootstrap path. It writes across tenants by design
  and is the only code that does; it is *not* reachable from the API.
* It only manages seeded fixtures. It never touches analysis runs, proposed actions or audit
  events, and never deletes rows. Removing a fixture from the files does not remove it from the
  database; use a fresh database (``docker compose down -v``) for a clean slate.
* All records are validated by Pydantic first; any inconsistency (unknown tenant, dangling
  customer reference, ...) aborts before the first write.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models import (
    ApplicationLog,
    Customer,
    DemoUser,
    Integration,
    KnowledgeDocument,
    Organization,
    ReleaseEvent,
    SyncEvent,
    Tenant,
    Ticket,
)
from app.seed import ids
from app.seed.documents import SeedDataError, SeedDocument, load_seed_documents
from app.seed.schemas import (
    SeedAppLog,
    SeedCustomer,
    SeedIntegration,
    SeedReleaseEvent,
    SeedSyncEvent,
    SeedTenant,
    SeedTicket,
    SeedUser,
)

DEFAULT_SEED_DIR = Path(__file__).resolve().parents[2] / "data" / "seed"

M = TypeVar("M", bound=BaseModel)


def _read(data_dir: Path, filename: str, model: type[M]) -> list[M]:
    path = data_dir / filename
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SeedDataError(f"missing seed file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SeedDataError(f"{filename}: invalid JSON: {exc}") from exc
    if not isinstance(raw, list):
        raise SeedDataError(f"{filename}: top level must be a JSON array")
    records: list[M] = []
    for index, item in enumerate(raw):
        try:
            records.append(model.model_validate(item))
        except ValidationError as exc:
            raise SeedDataError(f"{filename}[{index}]: {exc}") from exc
    return records


def upsert_rows(session: Session, model: type[Any], rows: list[dict[str, Any]]) -> None:
    """``INSERT .. ON CONFLICT (id) DO UPDATE`` for rows that all share the same keys."""
    if not rows:
        return
    table = model.__table__
    columns = set(rows[0])
    if any(set(r) != columns for r in rows):
        raise SeedDataError(f"{table.name}: rows must all define the same columns")
    stmt = pg_insert(table).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=["id"],
        set_={c: stmt.excluded[c] for c in columns if c != "id"},
    )
    session.execute(stmt)


def _require(known: set[Any], value: Any, what: str, where: str) -> None:
    if value not in known:
        raise SeedDataError(f"{where}: unknown {what} {value!r}")


@dataclass(frozen=True, slots=True)
class SeedBundle:
    """All seed records, parsed and referentially validated, but not yet written."""

    tenants: list[SeedTenant]
    users: list[SeedUser]
    customers: list[SeedCustomer]
    integrations: list[SeedIntegration]
    events: list[SeedSyncEvent]
    logs: list[SeedAppLog]
    releases: list[SeedReleaseEvent]
    tickets: list[SeedTicket]
    documents: list[SeedDocument]


def load_bundle(data_dir: Path = DEFAULT_SEED_DIR) -> SeedBundle:
    """Read and validate every seed file. Pure: touches no database."""
    bundle = SeedBundle(
        tenants=_read(data_dir, "tenants.json", SeedTenant),
        users=_read(data_dir, "users.json", SeedUser),
        customers=_read(data_dir, "customers.json", SeedCustomer),
        integrations=_read(data_dir, "integrations.json", SeedIntegration),
        events=_read(data_dir, "events.json", SeedSyncEvent),
        logs=_read(data_dir, "logs.json", SeedAppLog),
        releases=_read(data_dir, "release_events.json", SeedReleaseEvent),
        tickets=_read(data_dir, "tickets.json", SeedTicket),
        documents=load_seed_documents(data_dir / "documents"),
    )
    _validate_references(bundle)
    return bundle


def _validate_references(b: SeedBundle) -> None:
    tenant_slugs = {t.slug for t in b.tenants}
    customer_keys = {(c.tenant, c.external_ref) for c in b.customers}
    integration_keys = {(i.tenant, i.customer, i.integration_key) for i in b.integrations}
    for u in b.users:
        _require(tenant_slugs, u.tenant, "tenant", f"user {u.email}")
    for c in b.customers:
        _require(tenant_slugs, c.tenant, "tenant", f"customer {c.external_ref}")
    for i in b.integrations:
        _require(
            customer_keys, (i.tenant, i.customer), "customer", f"integration {i.integration_key}"
        )
    for e in b.events:
        _require(
            integration_keys,
            (e.tenant, e.customer, e.integration_key),
            "integration",
            f"event {e.key}",
        )
    for lg in b.logs:
        _require(tenant_slugs, lg.tenant, "tenant", f"log {lg.key}")
        if lg.customer is not None:
            _require(customer_keys, (lg.tenant, lg.customer), "customer", f"log {lg.key}")
    for t in b.tickets:
        _require(customer_keys, (t.tenant, t.customer), "customer", f"ticket {t.ticket_ref}")
    for d in b.documents:
        if d.manifest.tenant is not None:
            _require(tenant_slugs, d.manifest.tenant, "tenant", f"document {d.manifest.source_id}")
    for name, items in (
        ("tenant slug", [t.slug for t in b.tenants]),
        ("demo user email", [u.email for u in b.users]),
        ("customer", [(c.tenant, c.external_ref) for c in b.customers]),
        ("sync event key", [(e.tenant, e.key) for e in b.events]),
        ("log key", [(lg.tenant, lg.key) for lg in b.logs]),
        ("release event key", [r.key for r in b.releases]),
        ("ticket_ref", [(t.tenant, t.ticket_ref) for t in b.tickets]),
    ):
        duplicates = [k for k, n in Counter(items).items() if n > 1]
        if duplicates:
            raise SeedDataError(f"duplicate {name}: {duplicates}")


def document_row(d: SeedDocument) -> dict[str, Any]:
    """``knowledge_documents`` column values for a parsed document.

    Shared by the seeder and the Day 2 ingestion service so both write identical metadata for the
    same file. Ingestion-state columns are deliberately absent: re-seeding never resets them.
    """
    m = d.manifest
    return {
        "id": ids.document_id(m.tenant or ids.GLOBAL_SCOPE, m.source_id),
        "tenant_id": ids.tenant_id(m.tenant) if m.tenant else None,
        "visibility": m.visibility.value,
        "source_id": m.source_id,
        "title": m.title,
        "document_type": m.document_type.value,
        "integration_key": m.integration_key,
        "product_version": m.product_version,
        "effective_from": m.effective_from,
        "effective_to": m.effective_to,
        "content_hash": d.content_hash,
        "source_path": f"data/seed/documents/{d.path.name}",
        "status": m.status.value,
    }


def seed_all(session: Session, data_dir: Path = DEFAULT_SEED_DIR) -> dict[str, int]:
    """Load/refresh the synthetic dataset inside the caller's transaction.

    Returns the number of records processed per table. The caller commits.
    """
    bundle = load_bundle(data_dir)
    tenants, users, customers = bundle.tenants, bundle.users, bundle.customers
    integrations, events, logs = bundle.integrations, bundle.events, bundle.logs
    releases, tickets, documents = bundle.releases, bundle.tickets, bundle.documents

    # ---- writes, in FK dependency order -------------------------------------------------
    upsert_rows(
        session,
        Tenant,
        [
            {
                "id": ids.tenant_id(t.slug),
                "slug": t.slug,
                "name": t.name,
                "created_at": t.created_at,
            }
            for t in tenants
        ],
    )
    # Phase 5: every seeded tenant is a *demo* organization (synthetic data; no memberships).
    session.execute(
        pg_insert(Organization)
        .values(
            [
                {
                    "tenant_id": ids.tenant_id(t.slug),
                    "kind": "demo",
                    "status": "active",
                    "plan": "demo",
                }
                for t in tenants
            ]
        )
        .on_conflict_do_nothing(index_elements=["tenant_id"])
    )
    upsert_rows(
        session,
        DemoUser,
        [
            {
                "id": ids.user_id(u.email),
                "tenant_id": ids.tenant_id(u.tenant),
                "email": u.email,
                "display_name": u.display_name,
                "role": u.role.value,
                "is_active": True,
            }
            for u in users
        ],
    )
    upsert_rows(
        session,
        Customer,
        [
            {
                "id": ids.customer_id(c.tenant, c.external_ref),
                "tenant_id": ids.tenant_id(c.tenant),
                "external_ref": c.external_ref,
                "name": c.name,
                "plan": c.plan,
                "product_version": c.product_version,
                "status": c.status.value,
                "created_at": c.created_at,
            }
            for c in customers
        ],
    )
    upsert_rows(
        session,
        Integration,
        [
            {
                "id": ids.integration_id(i.tenant, i.customer, i.integration_key),
                "tenant_id": ids.tenant_id(i.tenant),
                "customer_id": ids.customer_id(i.tenant, i.customer),
                "integration_key": i.integration_key,
                "display_name": i.display_name,
                "status": i.status.value,
                "last_success_at": i.last_success_at,
                "last_attempt_at": i.last_attempt_at,
                "config_summary": i.config_summary,
            }
            for i in integrations
        ],
    )
    upsert_rows(
        session,
        SyncEvent,
        [
            {
                "id": ids.sync_event_id(e.tenant, e.key),
                "tenant_id": ids.tenant_id(e.tenant),
                "customer_id": ids.customer_id(e.tenant, e.customer),
                "integration_id": ids.integration_id(e.tenant, e.customer, e.integration_key),
                "event_type": e.event_type,
                "outcome": e.outcome.value,
                "error_code": e.error_code,
                "message": e.message,
                "occurred_at": e.occurred_at,
                "metadata": e.metadata,
            }
            for e in events
        ],
    )
    upsert_rows(
        session,
        ApplicationLog,
        [
            {
                "id": ids.app_log_id(lg.tenant, lg.key),
                "tenant_id": ids.tenant_id(lg.tenant),
                "customer_id": ids.customer_id(lg.tenant, lg.customer) if lg.customer else None,
                "integration_key": lg.integration_key,
                "severity": lg.severity.value,
                "error_code": lg.error_code,
                "message": lg.message,
                "occurred_at": lg.occurred_at,
                "metadata": lg.metadata,
            }
            for lg in logs
        ],
    )
    upsert_rows(
        session,
        ReleaseEvent,
        [
            {
                "id": ids.release_event_id(r.key),
                "integration_key": r.integration_key,
                "product_version": r.product_version,
                "release_name": r.release_name,
                "summary": r.summary,
                "occurred_at": r.occurred_at,
                "visibility": r.visibility,
            }
            for r in releases
        ],
    )
    upsert_rows(
        session,
        Ticket,
        [
            {
                "id": ids.ticket_id(t.tenant, t.ticket_ref),
                "tenant_id": ids.tenant_id(t.tenant),
                "customer_id": ids.customer_id(t.tenant, t.customer),
                "ticket_ref": t.ticket_ref,
                "subject": t.subject,
                "message": t.message,
                "integration_key": t.integration_key,
                "priority": t.priority.value,
                "status": t.status.value,
                "created_at": t.created_at,
            }
            for t in tickets
        ],
    )
    upsert_rows(session, KnowledgeDocument, [document_row(d) for d in documents])
    session.flush()

    return {
        "tenants": len(tenants),
        "demo_users": len(users),
        "customers": len(customers),
        "integrations": len(integrations),
        "sync_events": len(events),
        "application_logs": len(logs),
        "release_events": len(releases),
        "tickets": len(tickets),
        "knowledge_documents": len(documents),
    }
