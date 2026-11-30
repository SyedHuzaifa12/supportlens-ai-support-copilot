"""The harness for the Critic on/off evaluation: a throwaway database, the two arms, the paired
loop (P4.3).

Nothing here decides *what* is measured (that is :mod:`critic_eval`) or *how much may be
spent* (:mod:`governor`); this module only runs the arms and records what happened. It takes
its provider, its retrieval service and its database as arguments, so the very same loop runs
on a scripted provider in the unit tests and on the real one in the live run.

Two safeguards live in the loop itself:

* a pair is started only if enough token headroom remains for both of its arms;
* once the governor halts (HTTP 429 or the ceiling) the run in progress is marked
  ``INTERRUPTED``, is excluded from every comparison, and nothing further is started.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.evaluation.agentic import critic_eval as ce
from app.evaluation.agentic.governor import (
    CEILING_TOKENS,
    ExperimentStopped,
    GovernedTransport,
    TokenGovernor,
)
from app.evaluation.agentic.manifest import ROOT
from app.seed import ids
from app.seed.loader import DEFAULT_SEED_DIR

CONFIRMATION = "critic-onoff-v1"
DEMO_USERS = {
    "tenant_northstar": "ava.agent@northstar.example",
    "tenant_orbit": "omar.agent@orbit.example",
}
Execute = Callable[[dict[str, Any], str], dict[str, Any]]


# --------------------------------------------------------------------------------------------
# data: the dev cases as seed rows
# --------------------------------------------------------------------------------------------
def case_rows(cases: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The dev cases as seed-loader rows; related tickets belong to the same customer."""
    rows: dict[str, list[dict[str, Any]]] = {
        "customers.json": [],
        "integrations.json": [],
        "events.json": [],
        "logs.json": [],
        "tickets.json": [],
    }
    for c in cases:
        tenant, ref = c["tenant"], c["customer"]["external_ref"]
        integration = c["integration"]  # one case (no connector at all) has none
        key = integration["integration_key"] if integration else None
        rows["customers.json"].append({"tenant": tenant, **c["customer"]})
        if integration:
            rows["integrations.json"].append({"tenant": tenant, "customer": ref, **integration})
        rows["events.json"] += [
            {"tenant": tenant, "customer": ref, "integration_key": key, **e}
            for e in c["sync_events"]
        ]
        rows["logs.json"] += [
            {"tenant": tenant, "customer": ref, "integration_key": key, **log}
            for log in c["app_logs"]
        ]
        rows["tickets.json"].append({"tenant": tenant, "customer": ref, **c["ticket"]})
        rows["tickets.json"] += [
            {"tenant": tenant, "customer": ref, "message": t.get("message") or t["subject"], **t}
            for t in c["related_tickets"]
        ]
    return rows


def build_seed_dir(dest: Path, cases: list[dict[str, Any]], base: Path = DEFAULT_SEED_DIR) -> Path:
    """The standard seed data plus the dev cases, in ``dest`` (the repository copy is untouched)."""
    shutil.copytree(base, dest)
    for name, extra in case_rows(cases).items():
        path = dest / name
        existing = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(existing + extra, indent=1), encoding="utf-8")
    return dest


# --------------------------------------------------------------------------------------------
# a throwaway database
# --------------------------------------------------------------------------------------------
def _admin_url(url: str) -> str:
    return make_url(url).set(database="postgres").render_as_string(hide_password=False)


@contextmanager
def throwaway_database(base_url: str) -> Any:
    """Create ``p43_eval_<id>`` next to the configured database, migrate it, drop it afterwards."""
    name = f"p43_eval_{uuid.uuid4().hex[:10]}"
    new_url = make_url(base_url).set(database=name).render_as_string(hide_password=False)
    admin = create_engine(_admin_url(base_url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.attributes["sqlalchemy_url"] = new_url
        cfg.attributes["configure_logging"] = False
        command.upgrade(cfg, "head")
        yield new_url
    finally:
        with admin.connect() as conn:
            conn.execute(
                text("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :n"),
                {"n": name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        admin.dispose()


# --------------------------------------------------------------------------------------------
# the arms
# --------------------------------------------------------------------------------------------
def arm_settings(base: Settings, arm: str) -> Settings:
    """A3 = evidence + knowledge + supervisor; A4 = A3 + Critic. Nothing else differs."""
    if arm not in ce.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return base.model_copy(
        update={
            "llm_model": ce.MODEL,
            "llm_reasoning_effort": "low",
            "llm_fallback_provider": "",  # one provider: a fallback would add unmetered requests
            # Pacing waits (the 8,000 tokens-per-minute limit) happen inside these latency guards.
            # They are relaxed identically in both arms so that a wait cannot trigger a deadline
            # fallback; they are not quality parameters.
            "analysis_max_seconds": 900,
            "evidence_agent_deadline_seconds": 180,
            "evidence_agent_enabled": True,
            "knowledge_agent_enabled": True,
            "orchestration_mode": "supervisor",
            "critic_enabled": arm == "A4",
        }
    )


class Harness:
    """Runs one analysis for a (case, arm) through the real application service."""

    def __init__(
        self,
        base_settings: Settings,
        session_factory: sessionmaker[Session],
        retrieval: Any,
        llm: Any,
        clock: datetime,
    ) -> None:
        self.base_settings = base_settings
        self.factory = session_factory
        self.retrieval = retrieval
        self.llm = llm
        self.clock = clock

    def execute(self, case: dict[str, Any], arm: str) -> dict[str, Any]:
        from app.services.analysis_service import AnalysisDeps, AnalysisService
        from app.services.identity_service import DemoIdentityProvider

        settings = arm_settings(self.base_settings, arm)
        deps = AnalysisDeps(
            settings=settings,
            session_factory=self.factory,
            llm_provider=lambda: self.llm,
            retrieval_provider=lambda: self.retrieval,
            clock=lambda: self.clock,
        )
        with self.factory() as session:
            ctx = DemoIdentityProvider(settings).resolve(session, DEMO_USERS[case["tenant"]])
            service = AnalysisService(session, ctx, deps)
            ticket = ids.ticket_id(case["tenant"], case["ticket"]["ticket_ref"])
            response = service.analyse(ticket, force_refresh=True)
            run = service.get_run(response.run_id).model_dump(mode="json")
        run["_run_id"] = str(response.run_id)
        return run


def governed_llm(
    settings: Settings, governor: TokenGovernor, inner: httpx.BaseTransport | None = None
) -> Any:
    """The application's LLM service with the governor on its HTTP boundary and its back-off."""
    from app.agents.llm import build_llm_service

    transport = GovernedTransport(inner or httpx.HTTPTransport(), governor)
    llm = build_llm_service(settings, http_client=httpx.Client(transport=transport))
    # the adapter's back-off never outlives a halt
    llm._sleep = governor.sleep_unless_halted  # type: ignore[attr-defined]
    return llm


# --------------------------------------------------------------------------------------------
# the paired loop
# --------------------------------------------------------------------------------------------
def run_arm(
    case: dict[str, Any],
    arm: str,
    position: int,
    execute: Execute,
    governor: TokenGovernor,
    clock: Callable[[], float] = time.monotonic,
) -> ce.ArmRun:
    result = ce.ArmRun(case_id=case["case_id"], arm=arm, position=position)
    governor.label = f"{case['case_id']}/{arm}"
    used0, records0, paced0 = (
        governor.used_tokens,
        len(governor.records),
        governor.paced_seconds_total,
    )
    started = clock()
    run: dict[str, Any] | None = None
    try:
        run = execute(case, arm)
    except ExperimentStopped as exc:
        result.error = f"STOPPED:{exc.reason}"
    except Exception as exc:  # a failed analysis is a result, not a reason to lose the others
        result.error = f"{type(exc).__name__}"
    result.wall_ms = (clock() - started) * 1000
    result.pacing_wait_ms = (governor.paced_seconds_total - paced0) * 1000
    result.tokens_actual = governor.used_tokens - used0
    result.provider_requests = len(governor.records) - records0
    if governor.halted:
        # A halt during the run leaves it partial (workers degrade once requests are refused): not
        # comparable.
        result.status = "INTERRUPTED"
        result.error = result.error or f"HALTED:{governor.halted}"
    elif run is None:
        result.status = "ERROR"
    else:
        result.status = "RAN"
    if run is not None and result.status == "RAN":
        result.run_id = run.get("_run_id")
        result.score = ce.score_case(run, case)
        result.critic = ce.critic_view(run)
        result.routing = ce.routing_view(run)
        llm = (run.get("diagnostics") or {}).get("llm") or {}
        result.app_reported_tokens = int(llm.get("input_tokens", 0)) + int(
            llm.get("output_tokens", 0)
        )
        result.app_duration_ms = float(
            (run.get("diagnostics") or {}).get("total_duration_ms") or 0.0
        )
    return result


def run_paired(
    cases: list[dict[str, Any]],
    execute: Execute,
    governor: TokenGovernor,
    *,
    headroom: int = ce.PAIR_START_HEADROOM_TOKENS,
    on_run: Callable[[ce.ArmRun], None] | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> tuple[list[ce.ArmRun], str | None]:
    """Run every case through A3 and A4, counterbalanced. Returns ``(runs, stopped_reason)``."""
    runs: list[ce.ArmRun] = []
    for index, case in enumerate(cases):
        if governor.halted:
            return runs, governor.halted
        remaining = governor.ceiling - governor.used_tokens - governor.in_flight_worst
        if remaining < headroom:
            return (
                runs,
                f"INSUFFICIENT_HEADROOM ({remaining:,} tokens left; a pair needs {headroom:,})",
            )
        for position, arm in enumerate(ce.arm_order(index), start=1):
            try:
                governor.drain()  # every run starts with an empty TPM window
            except ExperimentStopped:
                return runs, governor.halted
            result = run_arm(case, arm, position, execute, governor)
            runs.append(result)
            log(
                f"{case['case_id']} {arm}: {result.status} tokens={result.tokens_actual} "
                f"requests={result.provider_requests} used={governor.used_tokens}"
            )
            if on_run:
                on_run(result)
            if result.status != "RAN" and governor.halted:
                return runs, governor.halted
    return runs, None


# --------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------
def preregister(settings: Settings, out_dir: Path) -> dict[str, Any]:
    body = ce.preregistration(settings)
    path = out_dir / ce.PREREGISTRATION.name
    ce.write_new(path, json.dumps(body, indent=2) + "\n")
    print(f"wrote {path}")
    return body


def refusal(settings: Settings, confirm: str | None) -> str | None:
    """Why the live run may not start (``None`` if it may). Checked before anything is created."""
    if confirm != CONFIRMATION:
        return f"the live Critic evaluation is a one-time run; pass --confirm-live {CONFIRMATION}"
    if os.environ.get("RUN_LIVE_GROQ_TESTS") != "1":
        return "the live run spends Groq quota; set RUN_LIVE_GROQ_TESTS=1"
    if not settings.llm_configured:
        return "a Groq key is required"
    if settings.llm_model != ce.MODEL:
        return f"LLM_MODEL must be {ce.MODEL} for this experiment (it is {settings.llm_model!r})"
    problems = ce.preregistration_problems(ce.PREREGISTRATION)
    if problems:
        return "; ".join(problems)
    return None


def progress_recorder(path: Path) -> Callable[[ce.ArmRun], None]:
    """Append each finished run to ``path`` at once: a crash never loses runs already paid for."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def record(result: ce.ArmRun) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result.as_dict()) + "\n")

    return record


def run_live(settings: Settings, out_dir: Path) -> int:
    from app.core.logging import configure_logging
    from app.evaluation.runner import check_corpus_embedded_by
    from app.rag.chunking import ChunkingConfig
    from app.rag.factory import build_retrieval_service
    from app.rag.ingestion.service import DocumentIngestionService
    from app.seed.loader import seed_all

    configure_logging("WARNING")
    cases = ce.case_order(ce.load_cases())
    order = [c["case_id"] for c in cases]
    json_path = out_dir / f"{ce.OUT_NAME}.json"
    md_path = out_dir / f"{ce.OUT_NAME}.md"
    for path in (json_path, md_path):
        if path.exists():
            raise SystemExit(f"{path} already exists; reports are never overwritten")
    governor = TokenGovernor(ceiling=CEILING_TOKENS)
    progress = out_dir / f".{ce.OUT_NAME}.progress.jsonl"

    record = progress_recorder(progress)

    started = datetime.now(UTC)
    with tempfile.TemporaryDirectory() as tmp, throwaway_database(settings.database_url) as db_url:
        seed_dir = build_seed_dir(Path(tmp) / "seed", ce.load_cases())
        local = settings.model_copy(update={"database_url": db_url})
        from app.db.session import create_db_engine, create_session_factory

        engine = create_db_engine(local)
        try:
            factory = create_session_factory(engine)
            with factory() as session, session.begin():
                seed_all(session, seed_dir)
            retrieval = build_retrieval_service(local)  # one embedder, shared with ingestion
            DocumentIngestionService(
                factory,
                retrieval.embedder,
                ChunkingConfig(local.chunk_size_tokens, local.chunk_overlap_tokens),
            ).ingest_directory(seed_dir / "documents", force=False)
            with factory() as session:
                check_corpus_embedded_by(session, retrieval.embedder.identity.id)
            llm = governed_llm(arm_settings(local, "A3"), governor)
            harness = Harness(local, factory, retrieval, llm, ce.eval_clock())
            runs, stopped = run_paired(
                cases,
                harness.execute,
                governor,
                on_run=record,
                log=lambda m: print(m, file=sys.stderr),
            )
        finally:
            engine.dispose()
    meta = {
        "kind": "LIVE, real Groq provider, dev split only",
        "model": ce.MODEL,
        "generated_at": started.strftime("%Y-%m-%d %H:%M UTC"),
        "dev_cases_sha256": ce.text_sha256(ce.DEV_CASES),
        "preregistration_sha256": ce.preregistration_sha256(),
        "embedding_model": retrieval.embedder.identity.model,
        "settings": {
            "llm_max_retries": local.llm_max_retries,
            "llm_max_repair_attempts": local.llm_max_repair_attempts,
        },
    }
    report = ce.build_report(
        runs, governor=governor.summary(), stopped=stopped, meta=meta, order=order
    )
    ce.write_new(json_path, json.dumps(report, indent=2, default=str) + "\n")
    ce.write_new(md_path, ce.render_markdown(report))
    progress.unlink(missing_ok=True)
    print(f"wrote {json_path}\nwrote {md_path}")
    return 0


def cli(command_name: str, settings: Settings, out_dir: Path, confirm: str | None) -> int:
    if command_name == "critic-preregister":
        preregister(settings, out_dir)
        return 0
    why = refusal(settings, confirm)
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 2
    return run_live(settings, out_dir)
