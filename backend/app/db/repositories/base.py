"""Tenant-scoped repository base.

Rules every tenant-owned repository follows (see docs/02 section 8):

* The tenant is fixed at construction and comes from the server-resolved ``RequestContext``
  (or, in workflows, from state injected by the backend) - never from an LLM or client body.
* Every SELECT is built from :meth:`_select`, which always adds ``tenant_id = :tenant``.
* **Never** use ``Session.get`` / ``Session.execute(select(Model))`` directly for tenant-owned
  models: both bypass the tenant predicate. ``tests/security/test_repository_discipline.py``
  enforces this.
* Writes go through :meth:`add`, which refuses an entity belonging to another tenant.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection
from typing import Any, ClassVar, Generic, TypeVar

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.core.exceptions import TenantMismatchError

ModelT = TypeVar("ModelT")


class TenantScopedRepository(Generic[ModelT]):  # noqa: UP046 - keep TypeVar style simple
    model: ClassVar[type[Any]]
    #: Name of the column that ties a row to one customer (``None`` when the model has none).
    customer_key: ClassVar[str | None] = None

    def __init__(self, session: Session, tenant_id: uuid.UUID) -> None:
        if not isinstance(tenant_id, uuid.UUID):
            raise TypeError("tenant_id must be a uuid.UUID resolved by the server")
        self.session = session
        self.tenant_id = tenant_id

    # -- scoped query construction -------------------------------------------------------
    def _select(self, *entities: Any) -> Select[Any]:
        """``SELECT`` over the model (or given entities) pre-filtered to this tenant."""
        stmt = select(*entities) if entities else select(self.model)
        return stmt.where(self.model.tenant_id == self.tenant_id)

    # -- common operations ---------------------------------------------------------------
    def get(self, entity_id: uuid.UUID) -> ModelT | None:
        """Fetch by primary key *within this tenant*; ``None`` if absent or owned by another."""
        result: ModelT | None = self.session.execute(
            self._select().where(self.model.id == entity_id)
        ).scalar_one_or_none()
        return result

    def existing_ids(
        self, ids: Collection[uuid.UUID], *, customer_id: uuid.UUID | None = None
    ) -> set[uuid.UUID]:
        """Which of ``ids`` exist *in this tenant* (and, when given, belong to ``customer_id``).

        Used to re-check provenance at verification time; an id of another tenant is "missing".
        """
        if not ids:
            return set()
        stmt = self._select(self.model.id).where(self.model.id.in_(list(ids)))
        if customer_id is not None and self.customer_key:
            stmt = stmt.where(getattr(self.model, self.customer_key) == customer_id)
        return set(self.session.execute(stmt).scalars())

    def add(self, entity: ModelT) -> ModelT:
        """Stage a new entity, refusing one that belongs to a different tenant."""
        entity_tenant = getattr(entity, "tenant_id", None)
        if entity_tenant is None:
            # Auto-assign only when the caller left it unset; never overwrite a mismatch.
            entity.tenant_id = self.tenant_id  # type: ignore[attr-defined]
        elif entity_tenant != self.tenant_id:
            raise TenantMismatchError(
                f"{type(entity).__name__} tenant {entity_tenant} != repository tenant "
                f"{self.tenant_id}"
            )
        self.session.add(entity)
        return entity
