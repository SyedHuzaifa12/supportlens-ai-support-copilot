"""Metadata eligibility: the one place that decides which chunks may even be *considered*.

Both retrievers (dense and BM25) build their candidate set from :func:`eligible_chunk_query`, so
an inaccessible, stale, superseded, out-of-window, wrong-integration or wrong-version chunk is
excluded *in SQL, before it can enter any ranking*. Nothing downstream filters it out later -
and nothing downstream could ever see it.

A chunk is eligible for ``tenant_id`` + ``filters`` iff its document:

1. is visible to the tenant - the Day 1 :func:`visible_to` rule (explicitly ``global``, or
   private to *this* tenant). That function is reused, never re-implemented;
2. is ``status = 'active'`` (superseded / archived documents never surface);
3. is ``ingestion_status = 'ingested'`` and ``ingested_content_hash = content_hash`` (chunks of
   content that has since changed are stale and not served until re-ingestion);
4. is effective at ``as_of``: ``effective_from <= as_of < effective_to`` (open ends allowed);
5. matches the integration filter - a document with no ``integration_key`` is generic (e.g. the
   support policy) and always matches; one with a key must equal the requested key;
6. matches the product-version filter the same way (``NULL`` = applies to all versions);
7. has an allowed ``document_type`` when that filter is given.

As defence in depth the chunk's own ``tenant_id`` must also be NULL or this tenant (a database
trigger already forces it to equal its document's).
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import ColumnElement, Select, and_, func, or_, select
from sqlalchemy.orm import Session

from app.core.enums import DocumentStatus, IngestionStatus
from app.db.models import DocumentChunk, KnowledgeDocument
from app.db.repositories.knowledge import visible_to
from app.rag.query import RetrievalFilters
from app.rag.types import ChunkRecord

_KD = KnowledgeDocument
_DC = DocumentChunk


def document_eligibility(tenant_id: uuid.UUID, filters: RetrievalFilters) -> ColumnElement[bool]:
    """SQL predicate over ``knowledge_documents`` (see module docstring for the rules)."""
    if not isinstance(tenant_id, uuid.UUID):
        raise TypeError("tenant_id must be a uuid.UUID resolved by the server")
    conditions: list[ColumnElement[bool]] = [
        visible_to(tenant_id, _KD),
        _KD.status == DocumentStatus.ACTIVE.value,
        _KD.ingestion_status == IngestionStatus.INGESTED.value,
        _KD.ingested_content_hash == _KD.content_hash,
        or_(_KD.effective_from.is_(None), _KD.effective_from <= filters.as_of),
        or_(_KD.effective_to.is_(None), _KD.effective_to > filters.as_of),
    ]
    if filters.integration_key is not None:
        conditions.append(
            or_(_KD.integration_key.is_(None), _KD.integration_key == filters.integration_key)
        )
    if filters.product_version is not None:
        conditions.append(
            or_(_KD.product_version.is_(None), _KD.product_version == filters.product_version)
        )
    if filters.document_types:
        conditions.append(_KD.document_type.in_(filters.document_types))
    return and_(*conditions)


def chunk_columns() -> list[Any]:
    """Columns needed to build a :class:`ChunkRecord` (the embedding vector is NOT selected)."""
    return [
        _DC.id,
        _DC.document_id,
        _KD.source_id,
        _KD.title,
        _KD.document_type,
        _KD.integration_key,
        _KD.product_version,
        _KD.effective_from,
        _KD.effective_to,
        _KD.visibility,
        _KD.tenant_id,
        _KD.status,
        _DC.section_path,
        _DC.chunk_index,
        _DC.content,
        _DC.content_hash,
        _DC.token_count,
        _DC.metadata_["char_start"].as_integer(),
        _DC.metadata_["char_end"].as_integer(),
    ]


def chunk_eligibility(tenant_id: uuid.UUID, filters: RetrievalFilters) -> ColumnElement[bool]:
    """Document eligibility plus the chunk-level tenant guard (defence in depth)."""
    return and_(
        document_eligibility(tenant_id, filters),
        or_(_DC.tenant_id.is_(None), _DC.tenant_id == tenant_id),
    )


def eligible_chunk_query(
    tenant_id: uuid.UUID, filters: RetrievalFilters, *extra_columns: Any
) -> Select[Any]:
    """``SELECT <chunk columns>, *extra`` restricted to eligible chunks of eligible documents."""
    return (
        select(*chunk_columns(), *extra_columns)
        .select_from(_DC)
        .join(_KD, _KD.id == _DC.document_id)
        .where(chunk_eligibility(tenant_id, filters))
    )


def count_eligible_chunks(
    session: Session,
    tenant_id: uuid.UUID,
    filters: RetrievalFilters,
    *extra_where: ColumnElement[bool],
) -> int:
    """Number of eligible chunks (optionally narrowed further); same predicate as retrieval."""
    stmt = (
        select(func.count())
        .select_from(_DC)
        .join(_KD, _KD.id == _DC.document_id)
        .where(chunk_eligibility(tenant_id, filters), *extra_where)
    )
    return int(session.execute(stmt).scalar_one())


def row_to_record(row: Any) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=row[0],
        document_id=row[1],
        source_id=row[2],
        document_title=row[3],
        document_type=row[4],
        integration_key=row[5],
        product_version=row[6],
        effective_from=row[7],
        effective_to=row[8],
        visibility=row[9],
        tenant_id=row[10],
        document_status=row[11],
        section_path=row[12],
        chunk_index=row[13],
        content=row[14],
        content_hash=row[15],
        token_count=row[16],
        char_start=row[17],
        char_end=row[18],
    )


#: Number of leading columns in :func:`chunk_columns` (extra columns start at this index).
CHUNK_COLUMN_COUNT = 19
