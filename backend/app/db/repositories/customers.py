"""Customer and integration access (tenant-scoped)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.db.models import Customer, Integration
from app.db.repositories.base import TenantScopedRepository


class CustomerRepository(TenantScopedRepository[Customer]):
    model = Customer
    customer_key = "id"

    def get_by_external_ref(self, external_ref: str) -> Customer | None:
        stmt = self._select().where(Customer.external_ref == external_ref)
        return self.session.execute(stmt).scalar_one_or_none()

    def list(self, *, limit: int = 200, offset: int = 0) -> Sequence[Customer]:
        stmt = self._select().order_by(Customer.name, Customer.id).limit(limit).offset(offset)
        return self.session.execute(stmt).scalars().all()


class IntegrationRepository(TenantScopedRepository[Integration]):
    model = Integration
    customer_key = "customer_id"

    def get_for_customer(self, customer_id: uuid.UUID, integration_key: str) -> Integration | None:
        stmt = self._select().where(
            Integration.customer_id == customer_id,
            Integration.integration_key == integration_key,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_for_customer(self, customer_id: uuid.UUID) -> Sequence[Integration]:
        stmt = (
            self._select()
            .where(Integration.customer_id == customer_id)
            .order_by(Integration.integration_key)
        )
        return self.session.execute(stmt).scalars().all()
