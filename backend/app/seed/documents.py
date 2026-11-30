"""Seed knowledge documents: Markdown files with YAML front matter.

Day 1 registers each document's metadata and content hash in ``knowledge_documents``.
Chunking and embedding are Day 2's ingestion pipeline; it reuses this parser.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.core.hashing import sha256_text
from app.seed.schemas import DocumentManifest


class SeedDataError(ValueError):
    """Seed data is malformed or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class SeedDocument:
    manifest: DocumentManifest
    body: str
    content_hash: str
    path: Path


def split_front_matter(raw: str) -> tuple[dict[str, object], str]:
    """Split ``---\\n<yaml>\\n---\\n<body>``. Raises :class:`SeedDataError` if absent/invalid."""
    text = raw.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise SeedDataError("document must start with a '---' YAML front matter block")
    end = text.find("\n---\n", 4)
    if end == -1:
        raise SeedDataError("front matter block is not closed with '---'")
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError as exc:
        raise SeedDataError(f"invalid YAML front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise SeedDataError("front matter must be a YAML mapping")
    return meta, text[end + len("\n---\n") :].strip() + "\n"


def parse_document(path: Path) -> SeedDocument:
    """Parse and validate one document file. Raises :class:`SeedDataError` (naming the file)."""
    try:
        meta, body = split_front_matter(path.read_text(encoding="utf-8"))
        manifest = DocumentManifest.model_validate(meta)
    except (SeedDataError, ValidationError, UnicodeDecodeError) as exc:
        raise SeedDataError(f"{path.name}: {exc}") from exc
    return SeedDocument(manifest=manifest, body=body, content_hash=sha256_text(body), path=path)


def document_files(directory: Path) -> list[Path]:
    """Supported document files (Markdown and plain text), in a stable order."""
    return sorted(directory.glob("*.md")) + sorted(directory.glob("*.txt"))


def load_seed_documents(directory: Path) -> list[SeedDocument]:
    docs: list[SeedDocument] = []
    seen: set[tuple[str | None, str]] = set()
    for path in document_files(directory):
        doc = parse_document(path)
        key = (doc.manifest.tenant, doc.manifest.source_id)
        if key in seen:
            raise SeedDataError(f"{path.name}: duplicate source_id {doc.manifest.source_id!r}")
        seen.add(key)
        docs.append(doc)
    return docs
