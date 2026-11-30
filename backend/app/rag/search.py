"""``python -m app.rag.search "<query>" --tenant tenant_northstar [...]`` - operator diagnostics.

Runs the real pipeline for a tenant (named by slug, as an operator would) and prints the final
evidence plus per-stage diagnostics. This is a developer tool, not an API: it bypasses the HTTP
identity layer on purpose and must never be exposed to end users.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.repositories import TenantRepository
from app.db.session import create_db_engine, create_session_factory
from app.rag.factory import build_retrieval_service
from app.rag.models import ModelUnavailableError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a retrieval query (diagnostics tool).")
    parser.add_argument("query")
    parser.add_argument("--tenant", required=True, help="tenant slug, e.g. tenant_northstar")
    parser.add_argument("--integration", default=None)
    parser.add_argument("--version", default=None, help="customer product version, e.g. 4.2")
    parser.add_argument("--as-of", default=None, help="ISO timestamp (default: now)")
    parser.add_argument("--top", type=int, default=None)
    parser.add_argument("--diagnostics", action="store_true", help="print full stage diagnostics")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING")
    engine = create_db_engine(settings)
    try:
        with create_session_factory(engine)() as session:
            tenant = TenantRepository(session).get_by_slug(args.tenant)
            if tenant is None:
                print(json.dumps({"status": "failed", "error": f"unknown tenant {args.tenant!r}"}))
                return 1
            service = build_retrieval_service(settings)
            result = service.retrieve(
                session,
                tenant.id,
                args.query,
                integration_key=args.integration,
                product_version=args.version,
                as_of=datetime.fromisoformat(args.as_of) if args.as_of else None,
                final_top_k=args.top,
            )
    except ModelUnavailableError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    finally:
        engine.dispose()

    out = {
        "status": "ok",
        "retrieval_mode": result.diagnostics.retrieval_mode,
        "reranker_mode": result.diagnostics.reranker_mode,
        "degraded": result.diagnostics.degraded,
        "latency_ms": result.diagnostics.latency_ms,
        "evidence": [
            item.to_dict() | {"excerpt": item.excerpt[:160]} for item in result.evidence.items
        ],
    }
    if args.diagnostics:
        out["diagnostics"] = result.diagnostics.to_dict()
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
