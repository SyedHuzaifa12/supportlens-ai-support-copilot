"""document ingestion state

Day 2 needs to know, per document, whether its chunks are current. Adds:

* ``ingestion_status``        pending | ingested | failed | skipped_duplicate
* ``ingested_content_hash``   hash of the content the chunks were built from; retrieval requires
                              it to equal ``content_hash`` so stale chunks are never served
* ``ingested_at``, ``ingestion_error`` (sanitised, never content), ``chunk_count``

Existing rows (registered by the Day 1 seed, no chunks yet) become ``pending``.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-19
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "knowledge_documents",
        sa.Column("ingestion_status", sa.String(length=20), server_default="pending", nullable=False),
    )
    op.add_column(
        "knowledge_documents", sa.Column("ingested_content_hash", sa.String(length=64), nullable=True)
    )
    op.add_column(
        "knowledge_documents", sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("knowledge_documents", sa.Column("ingestion_error", sa.Text(), nullable=True))
    op.add_column(
        "knowledge_documents",
        sa.Column("chunk_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_knowledge_documents_ingestion_status"),
        "knowledge_documents",
        "ingestion_status IN ('pending', 'ingested', 'failed', 'skipped_duplicate')",
    )
    op.create_check_constraint(
        op.f("ck_knowledge_documents_chunk_count_non_negative"),
        "knowledge_documents",
        "chunk_count >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_knowledge_documents_chunk_count_non_negative"), "knowledge_documents", type_="check"
    )
    op.drop_constraint(
        op.f("ck_knowledge_documents_ingestion_status"), "knowledge_documents", type_="check"
    )
    op.drop_column("knowledge_documents", "chunk_count")
    op.drop_column("knowledge_documents", "ingestion_error")
    op.drop_column("knowledge_documents", "ingested_at")
    op.drop_column("knowledge_documents", "ingested_content_hash")
    op.drop_column("knowledge_documents", "ingestion_status")
