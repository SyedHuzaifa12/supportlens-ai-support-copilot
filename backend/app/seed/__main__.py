"""``python -m app.seed [--data-dir DIR]`` - load the synthetic dataset (idempotent)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import create_db_engine, create_session_factory
from app.seed.documents import SeedDataError
from app.seed.loader import DEFAULT_SEED_DIR, seed_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed SupportLens synthetic data (idempotent).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SEED_DIR)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    log = get_logger("seed")

    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    try:
        with factory() as session, session.begin():
            counts = seed_all(session, args.data_dir)
    except SeedDataError as exc:
        log.error("seed_failed", reason=str(exc))
        return 2
    finally:
        engine.dispose()

    log.info("seed_complete", **counts)
    print(json.dumps({"status": "ok", "records_processed": counts}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
