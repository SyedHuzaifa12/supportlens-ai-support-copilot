"""``python -m app.ops.demo_runs`` - precompute the public demo's runs with the REAL workflow.

The public demo is read-only (visitors cannot start analyses), so the investigations it shows must
already exist in its database. This operator command creates them by running the normal
:class:`~app.services.analysis_service.AnalysisService` - the same LangGraph workflow, live LLM
provider, retrieval, grounding verification and action/audit persistence as ``POST /analyse`` -
once per ticket.
Nothing is fabricated or copied: every stored run is a genuine output of the configured model.

Safety and cost rules:

* LIVE and quota-spending, so it refuses to run without ``--confirm-live precompute-demo-runs``.
* One attempt per ticket, never retried. An identical completed run is reused (no new spend).
* It stops at the first provider rate limit / quota answer instead of trying the remaining tickets.
* It acts as the demo tenant's first active support agent (a server-side, explicit operator choice);
  it never approves or rejects anything, so proposed actions stay pending for viewers to inspect.
* Prints one status line per ticket: no prompts, ticket text, model output or secrets.

Run it where the embedding/reranker models are cached (the local container with the ``hf_cache``
volume) against the target database; docs/08 section 13 has the exact command.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.core.enums import Role
from app.core.exceptions import AppError, ErrorCode
from app.core.security import RequestContext
from app.db.repositories import DemoUserRepository, TenantRepository, TicketRepository
from app.db.session import create_db_engine, create_session_factory

CONFIRM_TOKEN = "precompute-demo-runs"  # noqa: S105 - a confirmation phrase, not a secret
DEFAULT_TICKETS = ("NS-1001", "NS-1002", "NS-1003", "NS-1004")
STOP_CODES = frozenset(
    {ErrorCode.LLM_PROVIDER_RATE_LIMITED.value, ErrorCode.LLM_NOT_CONFIGURED.value}
)


@dataclass(frozen=True, slots=True)
class Outcome:
    ref: str
    status: str
    run_id: str | None = None
    reused: bool = False
    error_code: str | None = None


#: (ticket_id) -> (run_id, status, reused, error_code); injectable for tests.
Analyse = Callable[[uuid.UUID], tuple[uuid.UUID, str, bool, str | None]]


def run_tickets(
    refs: Sequence[str],
    resolve: Callable[[str], uuid.UUID | None],
    analyse: Analyse,
    *,
    pause_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    emit: Callable[[str], None] = print,
) -> list[Outcome]:
    outcomes: list[Outcome] = []
    for index, ref in enumerate(refs):
        ticket_id = resolve(ref)
        if ticket_id is None:
            outcomes.append(Outcome(ref, "TICKET_NOT_FOUND"))
            emit(f"{ref}: ticket not found in the demo tenant (skipped)")
            continue
        try:
            run_id, status, reused, code = analyse(ticket_id)
        except AppError as exc:
            outcomes.append(Outcome(ref, "REFUSED", error_code=exc.code.value))
            emit(f"{ref}: refused ({exc.code.value})")
            if exc.code.value in STOP_CODES:
                emit("stopping: the provider is not available; no further tickets attempted")
                break
            continue
        outcome = Outcome(ref, status, str(run_id), reused, code)
        outcomes.append(outcome)
        emit(
            f"{ref}: {status} run={run_id} reused={str(reused).lower()}"
            + (f" error={code}" if code else "")
        )
        if code in STOP_CODES:
            emit("stopping: provider rate limit/quota reached; no further tickets attempted")
            break
        if not reused and index < len(refs) - 1 and pause_seconds > 0:
            sleep(pause_seconds)  # respect the provider's tokens-per-minute window
    return outcomes


def _operator_context(session: object, settings: Settings) -> RequestContext:
    tenants = TenantRepository(session)  # type: ignore[arg-type]
    tenant = tenants.get_by_slug(settings.default_demo_tenant_id)
    if tenant is None:
        raise SystemExit(f"demo tenant {settings.default_demo_tenant_id!r} not found (seed first)")
    agent = DemoUserRepository(session).first_active_agent_for_tenant(tenant)  # type: ignore[arg-type]
    if agent is None:
        raise SystemExit("the demo tenant has no active support agent (seed first)")
    return RequestContext(
        user_id=agent.id,
        tenant_id=tenant.id,
        tenant_slug=tenant.slug,
        role=Role(agent.role),
        email=agent.email,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ops.demo_runs", description=__doc__)
    parser.add_argument("--confirm-live", default="", help=f"must be {CONFIRM_TOKEN!r}")
    parser.add_argument("--tickets", nargs="*", default=list(DEFAULT_TICKETS))
    parser.add_argument(
        "--pause", type=float, default=70.0, help="seconds between new analyses (TPM window)"
    )
    args = parser.parse_args(argv)
    if args.confirm_live != CONFIRM_TOKEN:
        print(
            f"Refusing: this makes LIVE LLM calls. Re-run with --confirm-live {CONFIRM_TOKEN}",
            file=sys.stderr,
        )
        return 2

    settings = get_settings()
    if not settings.llm_configured:
        print("Refusing: GROQ_API_KEY and LLM_MODEL must both be set.", file=sys.stderr)
        return 2

    # Imported here so `--help` and the refusals above never load the workflow stack.
    from app.agents.llm import build_llm_service
    from app.core.lazy import LazyProvider
    from app.rag.factory import build_retrieval_service
    from app.services.analysis_service import AnalysisDeps, AnalysisService

    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    deps = AnalysisDeps(
        settings=settings,
        session_factory=factory,
        llm_provider=LazyProvider(lambda: build_llm_service(settings)),
        retrieval_provider=LazyProvider(lambda: build_retrieval_service(settings)),
    )
    try:
        with factory() as session:
            ctx = _operator_context(session, settings)

        def resolve(ref: str) -> uuid.UUID | None:
            with factory() as session:
                ticket = TicketRepository(session, ctx.tenant_id).get_by_ref(ref)
                return ticket.id if ticket else None

        def analyse(ticket_id: uuid.UUID) -> tuple[uuid.UUID, str, bool, str | None]:
            with factory() as session:
                r = AnalysisService(session, ctx, deps).analyse(ticket_id, force_refresh=False)
                return r.run_id, r.status, r.reused, r.error.code if r.error else None

        outcomes = run_tickets(args.tickets, resolve, analyse, pause_seconds=args.pause)
    finally:
        engine.dispose()
    completed = sum(o.status.startswith("COMPLETED") for o in outcomes)
    print(f"done: {completed}/{len(args.tickets)} tickets have a completed run")
    return 0 if completed else 1


if __name__ == "__main__":
    sys.exit(main())
