"""Knowledge documents and their retrievable chunks (populated from Day 2)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.config import SCHEMA_EMBEDDING_DIMENSIONS
from app.core.enums import DocumentStatus, DocumentType, IngestionStatus, Visibility
from app.db.base import Base, check_in, created_at_column, uuid_pk

#: All-zero UUID used only inside the expression index to make NULL tenant (global) comparable.
GLOBAL_SCOPE_SENTINEL = "00000000-0000-0000-0000-000000000000"


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"
    __table_args__ = (
        # A document is either explicitly global (no tenant) or private to exactly one tenant.
        CheckConstraint(
            "(visibility = 'global' AND tenant_id IS NULL) "
            "OR (visibility = 'tenant' AND tenant_id IS NOT NULL)",
            name="visibility_matches_tenant",
        ),
        CheckConstraint(check_in("visibility", Visibility), name="visibility"),
        CheckConstraint(check_in("document_type", DocumentType), name="document_type"),
        CheckConstraint(check_in("status", DocumentStatus), name="status"),
        CheckConstraint(check_in("ingestion_status", IngestionStatus), name="ingestion_status"),
        CheckConstraint("chunk_count >= 0", name="chunk_count_non_negative"),
        CheckConstraint(
            "effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from",
            name="effective_window",
        ),
        # Same source + same content within the same scope is a duplicate.
        Index(
            "uq_knowledge_documents_scope_source_hash",
            text(f"COALESCE(tenant_id, '{GLOBAL_SCOPE_SENTINEL}'::uuid)"),
            "source_id",
            "content_hash",
            unique=True,
        ),
        Index("ix_knowledge_documents_filter", "visibility", "integration_key", "document_type"),
        # Phase 5: target of the composite FK from document_objects
        UniqueConstraint("tenant_id", "id", name="uq_knowledge_documents_tenant_id_id"),
        CheckConstraint(
            "storage_key IS NULL OR (tenant_id IS NOT NULL AND storage_backend IS NOT NULL)",
            name="uploads_are_tenant_owned",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=True, index=True
    )
    visibility: Mapped[str] = mapped_column(String(20), nullable=False)
    source_id: Mapped[str] = mapped_column(String(200), nullable=False)
    title: Mapped[str] = mapped_column(String(250), nullable=False)
    document_type: Mapped[str] = mapped_column(String(50), nullable=False)
    integration_key: Mapped[str | None] = mapped_column(String(80))
    product_version: Mapped[str | None] = mapped_column(String(50))
    effective_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    effective_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_path: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="active")
    created_at: Mapped[datetime] = created_at_column()

    # --- ingestion state (migration 0002) ---------------------------------------------------
    # A document is retrievable only while ``ingestion_status = 'ingested'`` AND
    # ``ingested_content_hash = content_hash``: if the registered content changes (e.g. the seed
    # is re-run after a file edit) its older chunks stop being served until re-ingestion.
    ingestion_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", server_default="pending"
    )
    ingested_content_hash: Mapped[str | None] = mapped_column(String(64))
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Short, sanitised description of the last ingestion failure (never document content).
    ingestion_error: Mapped[str | None] = mapped_column(Text)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    # --- customer uploads (migration 0004) --------------------------------------------------
    #: Sanitised display name only; never used to build a path or a storage key.
    original_filename: Mapped[str | None] = mapped_column(String(255))
    mime_type: Mapped[str | None] = mapped_column(String(100))
    size_bytes: Mapped[int | None] = mapped_column(Integer)
    uploaded_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    #: ``database`` (document_objects) or ``supabase`` (private Storage bucket).
    storage_backend: Mapped[str | None] = mapped_column(String(20))
    #: Server-generated ``<tenant>/<document>/<sha256>``; no user input.
    storage_key: Mapped[str | None] = mapped_column(String(300))


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_document_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        # A chunk's tenant must equal its document's tenant (NULL = global). A composite FK
        # cannot express that for NULL, so a trigger in the migration enforces it.
        # Exact (sequential) vector search is used for the tiny MVP corpus; an ANN index
        # (HNSW) is deliberately not created yet and will be introduced with a benchmark.
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=True, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str | None] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    embedding: Mapped[Any] = mapped_column(Vector(SCHEMA_EMBEDDING_DIMENSIONS), nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentObject(Base):
    """The original bytes of an uploaded document (``STORAGE_BACKEND=database``).

    Composite FK with ``ON DELETE CASCADE``: deleting the document deletes its chunks (existing
    cascade) *and* its object in the same transaction, so nothing of it stays retrievable.
    """

    __tablename__ = "document_objects"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "document_id"],
            ["knowledge_documents.tenant_id", "knowledge_documents.id"],
            name="fk_document_objects_tenant_document",
            ondelete="CASCADE",
        ),
        CheckConstraint("size_bytes >= 0", name="size_non_negative"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    content: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
