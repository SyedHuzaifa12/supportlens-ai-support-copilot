"""Knowledge document access with explicit visibility rules.

A document is visible to tenant T only if it is explicitly ``global`` OR it is private to T.
Documents of other tenants are never returned. Chunk-level retrieval (Day 2) must reuse
:func:`visible_to` so dense, BM25 and any future retriever share exactly one rule.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.orm import Session

from app.core.enums import Visibility
from app.db.models import KnowledgeDocument


def visible_to(tenant_id: uuid.UUID, model: Any = KnowledgeDocument) -> ColumnElement[bool]:
    """SQL predicate: global documents, or documents private to ``tenant_id``."""
    return or_(
        and_(model.visibility == Visibility.GLOBAL.value, model.tenant_id.is_(None)),
        and_(model.visibility == Visibility.TENANT.value, model.tenant_id == tenant_id),
    )


class KnowledgeDocumentRepository:
    def __init__(self, session: Session, tenant_id: uuid.UUID) -> None:
        if not isinstance(tenant_id, uuid.UUID):
            raise TypeError("tenant_id must be a uuid.UUID resolved by the server")
        self.session = session
        self.tenant_id = tenant_id

    def _visible_select(self) -> Any:
        return select(KnowledgeDocument).where(visible_to(self.tenant_id))

    def get(self, document_id: uuid.UUID) -> KnowledgeDocument | None:
        stmt = self._visible_select().where(KnowledgeDocument.id == document_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_source_id(self, source_id: str) -> KnowledgeDocument | None:
        stmt = self._visible_select().where(KnowledgeDocument.source_id == source_id)
        return self.session.execute(stmt).scalars().first()

    def list_visible(
        self,
        *,
        integration_key: str | None = None,
        document_type: str | None = None,
        status: str | None = None,
    ) -> Sequence[KnowledgeDocument]:
        stmt = self._visible_select()
        if integration_key is not None:
            stmt = stmt.where(KnowledgeDocument.integration_key == integration_key)
        if document_type is not None:
            stmt = stmt.where(KnowledgeDocument.document_type == document_type)
        if status is not None:
            stmt = stmt.where(KnowledgeDocument.status == status)
        stmt = stmt.order_by(KnowledgeDocument.source_id)
        return self.session.execute(stmt).scalars().all()
