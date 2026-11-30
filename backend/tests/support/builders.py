"""Builders for RAG value objects used by DB-free unit tests."""

from __future__ import annotations

import uuid
from typing import Any

from app.rag.types import Candidate, ChunkRecord


def make_record(n: int = 1, **overrides: Any) -> ChunkRecord:
    """A ChunkRecord whose chunk_id is derived from ``n`` (so tests can name chunks)."""
    base: dict[str, Any] = {
        "chunk_id": uuid.UUID(int=n),
        "document_id": uuid.UUID(int=1000 + n),
        "source_id": f"DOC-{n}",
        "document_title": f"Document {n}",
        "document_type": "runbook",
        "integration_key": "crm_sync",
        "product_version": None,
        "effective_from": None,
        "effective_to": None,
        "visibility": "global",
        "tenant_id": None,
        "document_status": "active",
        "section_path": f"Document {n} > Section",
        "chunk_index": 0,
        "content": f"content of chunk {n}",
        "content_hash": f"{n:064x}",
        "token_count": 10,
        "char_start": 0,
        "char_end": 100,
    }
    base.update(overrides)
    return ChunkRecord(**base)


def cand(n: int, rank: int, score: float = 1.0, **overrides: Any) -> Candidate:
    return Candidate(record=make_record(n, **overrides), score=score, rank=rank)
