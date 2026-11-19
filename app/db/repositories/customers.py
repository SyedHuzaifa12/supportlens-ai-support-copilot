"""Customer and integration access (tenant-scoped)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.db.models import Customer, Integration
from app.db.repositories.base import TenantScopedRepository


class CustomerRepository(TenantScopedRepository[Customer]):
    model = Customer

    def get_by_external_ref(self, external_ref: str) -> Customer | None:
        stmt = self._select().where(Customer.external_ref == external_ref)
        return self.session.execute(stmt).scalar_one_or_none()


class IntegrationRepository(TenantScopedRepository[Integration]):
    model = Integration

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
