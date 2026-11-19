"""``python -m app.rag.ingestion [--directory DIR] [--force]`` - ingest knowledge documents.

Run the seed first (``python -m app.seed``): it registers tenants and the document rows. Safe to
re-run; unchanged documents are skipped without any embedding work.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.rag.chunking import ChunkingConfig
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.ingestion.service import DocumentIngestionService
from app.rag.models import ModelUnavailableError
from app.seed.loader import DEFAULT_SEED_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest knowledge documents (idempotent).")
    parser.add_argument("--directory", type=Path, default=DEFAULT_SEED_DIR / "documents")
    parser.add_argument("--force", action="store_true", help="re-chunk and re-embed everything")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings)
    try:
        embedder = SentenceTransformerEmbedder(settings)
        _ = embedder.identity  # fail fast, with the prefetch hint, if the model is not cached
        service = DocumentIngestionService(
            create_session_factory(engine),
            embedder,
            ChunkingConfig(settings.chunk_size_tokens, settings.chunk_overlap_tokens),
        )
        report = service.ingest_directory(args.directory, force=args.force)
    except ModelUnavailableError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    finally:
        engine.dispose()

    print(json.dumps({"status": "failed" if report.failed else "ok", **report.summary()}, indent=2))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
