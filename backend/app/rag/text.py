"""The single definition of "the text a model or BM25 sees for a chunk".

Chunks are stored as raw section text. Small, section-scoped chunks lose their meaning without
their heading ("1. Confirm the evidence..." under *Resolution*), so every consumer - the embedder
at ingestion, BM25, and the cross-encoder - sees the *contextualised* text: heading path first.
Keeping one function guarantees ingestion and query time agree exactly.
"""

from __future__ import annotations


def contextual_text(document_title: str, section_path: str | None, content: str) -> str:
    """Heading path (prefixed by the document title when the path does not already start with it)
    followed by the chunk content."""
    if section_path and section_path.startswith(document_title):
        header = section_path
    elif section_path:
        header = f"{document_title} > {section_path}"
    else:
        header = document_title
    return f"{header}\n\n{content}"
