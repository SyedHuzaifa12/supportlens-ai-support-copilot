"""Query preparation and retrieval filters.

Everything here is deterministic and bounded - there is no LLM and no model call. The tenant is
*not* part of the query: it is a separate argument supplied by the server (see
``RetrievalService.retrieve``), so nothing derived from query text can widen access.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.enums import DocumentType
from app.rag.types import InvalidRetrievalFilter, RagError

MAX_QUERY_CHARS = 1000

_VERSION = re.compile(r"^v?(\d+)\.(\d+)(?:\.\d+)?(?:[-+][0-9A-Za-z.\-]+)?$")
_SNAKE_CODE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_HTTP_CODE = re.compile(r"\bhttp[\s_\-]?([1-5]\d{2})\b", re.IGNORECASE)


class EmptyQueryError(RagError, ValueError):
    """The query contains no searchable text."""


def normalise_version(value: str) -> str:
    """Reduce ``4.2``, ``v4.2.1`` or ``4.2.0-rc1`` to the compatibility key ``major.minor``."""
    match = _VERSION.match(value.strip())
    if not match:
        raise InvalidRetrievalFilter(f"unrecognised product version: {value!r}")
    return f"{match.group(1)}.{match.group(2)}"


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Eligibility constraints that are *not* tenancy.

    ``as_of`` is explicit so evaluation is reproducible; it defaults to "now" in the service.
    """

    as_of: datetime
    integration_key: str | None = None
    product_version: str | None = None  # already normalised to major.minor
    document_types: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None:
            raise InvalidRetrievalFilter("as_of must be timezone-aware")


@dataclass(frozen=True, slots=True)
class PreparedQuery:
    original: str
    #: Text for the dense retriever (whitespace-normalised, length-bounded).
    semantic_text: str
    #: Text for BM25: the same plus normalised error codes (e.g. "HTTP 429" -> http_429).
    lexical_text: str
    error_codes: tuple[str, ...]
    filters: RetrievalFilters


class QueryPreparer:
    """Normalise a support query and validate its filters."""

    def prepare(
        self,
        query: str,
        *,
        integration_key: str | None = None,
        product_version: str | None = None,
        document_types: list[str] | tuple[str, ...] | None = None,
        as_of: datetime | None = None,
    ) -> PreparedQuery:
        cleaned = " ".join(unicodedata.normalize("NFKC", query).split())[:MAX_QUERY_CHARS]
        if not cleaned:
            raise EmptyQueryError("query is empty")

        codes: list[str] = []
        for m in _HTTP_CODE.finditer(cleaned):
            codes.append(f"http_{m.group(1)}")
        codes.extend(_SNAKE_CODE.findall(cleaned.lower()))
        error_codes = tuple(dict.fromkeys(codes))  # de-duplicate, keep order
        lowered = cleaned.lower()
        extra = [c for c in error_codes if c not in lowered]
        lexical = " ".join([cleaned, *extra])

        valid_types = {t.value for t in DocumentType}
        if document_types is not None:
            unknown = set(document_types) - valid_types
            if unknown:
                raise InvalidRetrievalFilter(f"unknown document types: {sorted(unknown)}")

        filters = RetrievalFilters(
            as_of=as_of or datetime.now(UTC),
            integration_key=(integration_key or None),
            product_version=normalise_version(product_version) if product_version else None,
            document_types=tuple(document_types) if document_types else None,
        )
        return PreparedQuery(
            original=query,
            semantic_text=cleaned,
            lexical_text=lexical,
            error_codes=error_codes,
            filters=filters,
        )
