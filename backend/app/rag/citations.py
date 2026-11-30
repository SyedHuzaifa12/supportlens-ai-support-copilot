"""Stable citation IDs and their resolution.

A citation ID is ``kb:<chunk uuid>``. Chunk IDs are deterministic (derived from document ID,
chunk index and chunk content hash), so a citation stays valid across re-ingestion of unchanged
content and *stops* resolving once the cited text no longer exists.

:func:`resolve_citations` is the verification primitive Day 3/4 build on: every ID must resolve to
a **stored chunk and its parent document**, and the document must be visible to the requesting
tenant under the Day 1 :func:`visible_to` rule. Visibility is enforced inside the SQL query, so
an inaccessible chunk is indistinguishable from a non-existent one (no existence oracle).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk, KnowledgeDocument
from app.db.repositories.knowledge import visible_to
from app.rag.eligibility import chunk_columns, chunk_eligibility, row_to_record
from app.rag.query import RetrievalFilters
from app.rag.types import ChunkRecord

CITATION_PREFIX = "kb:"
_CITATION = re.compile(r"^kb:([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$")


def make_citation_id(chunk_id: uuid.UUID) -> str:
    return f"{CITATION_PREFIX}{chunk_id}"


def parse_citation_id(citation_id: str) -> uuid.UUID | None:
    """Return the chunk UUID, or ``None`` for anything that is not a well-formed citation ID."""
    match = _CITATION.match(citation_id.strip().lower()) if isinstance(citation_id, str) else None
    return uuid.UUID(match.group(1)) if match else None


@dataclass(frozen=True, slots=True)
class CitationResolution:
    resolved: dict[str, ChunkRecord]
    #: Malformed, non-existent *or inaccessible* IDs (deliberately not distinguished).
    unresolved: list[str]

    @property
    def all_resolved(self) -> bool:
        return not self.unresolved


def resolve_citations(
    session: Session,
    tenant_id: uuid.UUID,
    citation_ids: Iterable[str],
    *,
    require_eligible: RetrievalFilters | None = None,
) -> CitationResolution:
    """Resolve citations for ``tenant_id``.

    By default a citation resolves if its chunk exists and its document is *visible* to the
    tenant. Pass ``require_eligible`` to additionally require the full retrieval eligibility
    (active, ingested-and-fresh, effective at ``as_of``, integration/version match).
    """
    if not isinstance(tenant_id, uuid.UUID):
        raise TypeError("tenant_id must be a uuid.UUID resolved by the server")
    wanted: dict[str, uuid.UUID] = {}
    unresolved: list[str] = []
    for cid in dict.fromkeys(citation_ids):
        chunk_uuid = parse_citation_id(cid)
        if chunk_uuid is None:
            unresolved.append(cid)
        else:
            wanted[cid] = chunk_uuid

    found: dict[uuid.UUID, ChunkRecord] = {}
    if wanted:
        stmt = (
            select(*chunk_columns())
            .select_from(DocumentChunk)
            .join(KnowledgeDocument, KnowledgeDocument.id == DocumentChunk.document_id)
            .where(DocumentChunk.id.in_(set(wanted.values())))
        )
        if require_eligible is not None:
            stmt = stmt.where(chunk_eligibility(tenant_id, require_eligible))
        else:
            stmt = stmt.where(visible_to(tenant_id, KnowledgeDocument))
        found = {r.chunk_id: r for r in map(row_to_record, session.execute(stmt).all())}

    resolved: dict[str, ChunkRecord] = {}
    for cid, chunk_uuid in wanted.items():
        if chunk_uuid in found:
            resolved[cid] = found[chunk_uuid]
        else:
            unresolved.append(cid)
    return CitationResolution(resolved=resolved, unresolved=unresolved)
