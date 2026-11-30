"""``python -m app.worker [--once]`` - run the background worker (separate from the API process).

Reads the same configuration as the API. Several workers may run in parallel; jobs are claimed with
``FOR UPDATE SKIP LOCKED``. ``--once`` processes at most one job and exits (smoke tests, cron).
"""

from __future__ import annotations

import argparse

from app.agents.llm import build_llm_service
from app.core.config import get_settings
from app.core.lazy import LazyProvider
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.observability.errors import configure_error_reporting
from app.rag.factory import build_retrieval_service
from app.safety.redaction import configure_redaction
from app.services.analysis_service import AnalysisDeps
from app.services.integration_service import IntegrationDeps
from app.services.storage import build_object_store
from app.worker.runner import Worker, WorkerDeps, install_signal_handlers


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.worker")
    parser.add_argument("--once", action="store_true", help="process at most one job and exit")
    args = parser.parse_args()

    settings = get_settings()
    configure_redaction(
        extra_patterns=settings.redaction_extra_patterns,
        extra_sensitive_fields=settings.redaction_sensitive_fields,
    )
    configure_logging(settings.log_level)
    configure_error_reporting(settings, component="worker")
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    analysis = AnalysisDeps(
        settings=settings,
        session_factory=factory,
        llm_provider=LazyProvider(lambda: build_llm_service(settings)),
        retrieval_provider=LazyProvider(lambda: build_retrieval_service(settings)),
    )
    worker = Worker(
        WorkerDeps(
            settings=settings,
            session_factory=factory,
            analysis=analysis,
            integrations=IntegrationDeps(settings=settings, session_factory=factory),
            store=build_object_store(settings),
        )
    )
    install_signal_handlers(worker)
    try:
        if args.once:
            worker.maintenance()
            worker.run_once()
        else:
            worker.run_forever()
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
