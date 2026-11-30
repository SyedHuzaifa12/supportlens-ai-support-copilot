"""``python -m app.evaluation.agentic <command>``: the agentic upgrade evaluations (docs/09 s13).

Commands (all use the real models and the ingested corpus, like ``python -m app.evaluation``):

    calibrate-dev        dev split only, no LLM  -> agentic_p2_calibration_dev_v1.json
    retry-mocked-dev     dev split, scripted rewriter, forced + natural arms
                                                  -> agentic_p2_retry_mocked_dev_v1.json
    golden-regression    the 47-query golden set through the retry path (scripted rewriter)
                                                  -> agentic_p2_golden_regression_v1.json
    preregister          write the held-out pre-registration (no database, no model)
    critic-preregister   write the Critic on/off pre-registration (no database, no model)
    p5-preregister       write the P5.1 integrated-evaluation pre-registration (no database)
    p5-integrated        P5.1: A0-A4 on all dev + held-out cases, MOCKED provider, no live call
    critic-onoff         THE LIVE CRITIC ON/OFF RUN (P4.3). Needs --confirm-live critic-onoff-v1,
                         RUN_LIVE_GROQ_TESTS=1, a matching pre-registration; 400,000-token ceiling.
    heldout              THE HELD-OUT SPLIT. Needs --confirm-heldout <token>, RUN_LIVE_GROQ_TESTS=1
                         and a matching pre-registration; enforces an 8,000-token budget.

Every command first verifies the frozen datasets, and writes a new file under ``--output-dir``
(default ``reports/agentic_v1``): an existing file is never replaced, so no historical report can
be overwritten. Exit code 0 means the report was written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.evaluation.agentic import knowledge as kn
from app.evaluation.agentic.manifest import verify_datasets
from app.evaluation.dataset import DEFAULT_DATASET, load_dataset
from app.evaluation.runner import check_corpus_embedded_by
from app.rag.factory import build_retrieval_service
from app.rag.pipeline import RetrievalService

DEFAULT_OUT = Path("reports/agentic_v1")


def write_new(path: Path, payload: dict[str, Any]) -> None:
    """Create ``path``; refuse to touch an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} already exists; reports are never overwritten")
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def stamp(extra: dict[str, Any], service: RetrievalService, settings: Any) -> dict[str, Any]:
    identity = service.embedder.identity
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "ticket_query_dataset_sha256": kn.dataset_sha256(),
        "embedding": {"model": identity.model, "revision": identity.revision},
        "retrieval": {
            "final_top_k": settings.retrieval_final_top_k,
            "reranker_enabled": settings.reranker_enabled,
        },
        "thresholds_configured": {
            "w2_weak_score_threshold": settings.knowledge_weak_score_threshold,
            "w3_min_distinct_docs": settings.knowledge_min_distinct_docs,
        },
        **extra,
    }


scripted = kn.scripted_rewriter


def run_command(args: argparse.Namespace) -> int:
    problems = verify_datasets()
    if problems:
        print("\n".join(f"MISMATCH: {p}" for p in problems), file=sys.stderr)
        return 1
    if args.command in ("p5-preregister", "p5-integrated"):
        from app.evaluation.agentic import integrated_eval

        return integrated_eval.cli(
            args.command, get_settings().database_url, args.output_dir, args.confirm_heldout_mocked
        )
    if args.command in ("critic-preregister", "critic-onoff"):
        from app.evaluation.agentic import critic_live

        return critic_live.cli(args.command, get_settings(), args.output_dir, args.confirm_live)
    if args.command == "heldout":
        refusal = heldout_refusal(args)
        if refusal:
            print(f"refused: {refusal}", file=sys.stderr)
            return 2

    settings = get_settings()
    configure_logging("WARNING")
    if args.command == "preregister":
        body = preregister(settings)
        write_new(args.output_dir / body.pop("_filename"), body)
        return 0
    engine = create_db_engine(settings)
    try:
        service = build_retrieval_service(settings)
        with create_session_factory(engine)() as session:
            check_corpus_embedded_by(session, service.embedder.identity.id)
            body = COMMANDS[args.command](args, service, session, settings)
    finally:
        engine.dispose()
    write_new(args.output_dir / body.pop("_filename"), body)
    return 0


def calibrate_dev(
    args: argparse.Namespace, service: RetrievalService, session: Session, settings: Any
) -> dict[str, Any]:
    queries = kn.load_ticket_queries(kn.DEV)  # the dev split only: never the held-out one
    probes = [kn.probe_first_pass(service, session, q) for q in queries]
    return {
        "_filename": "agentic_p2_calibration_dev_v1.json",
        **stamp({"split": kn.DEV, "kind": "calibration (no LLM)"}, service, settings),
        **kn.calibrate(probes),
    }


def retry_mocked_dev(
    args: argparse.Namespace, service: RetrievalService, session: Session, settings: Any
) -> dict[str, Any]:
    queries = kn.load_ticket_queries(kn.DEV)
    arms = {
        "forced_retry_all_queries": kn.evaluate_retry_path(
            service, session, queries, scripted, force=True
        ),
        "natural_w1_only": kn.evaluate_retry_path(service, session, queries, scripted, force=False),
    }
    return {
        "_filename": "agentic_p2_retry_mocked_dev_v1.json",
        **stamp(
            {
                "split": kn.DEV,
                "kind": "MOCKED rewriter (deterministic stand-in: mechanism only, not LLM quality)",
            },
            service,
            settings,
        ),
        "arms": arms,
    }


def golden_regression(
    args: argparse.Namespace, service: RetrievalService, session: Session, settings: Any
) -> dict[str, Any]:
    queries = kn.from_golden(load_dataset(DEFAULT_DATASET))
    return {
        "_filename": "agentic_p2_golden_regression_v1.json",
        **stamp(
            {"split": "golden47", "kind": "MOCKED rewriter, retry forced on every query"},
            service,
            settings,
        ),
        "forced_retry_all_queries": kn.evaluate_retry_path(
            service, session, queries, scripted, force=True
        ),
    }


def live_settings(settings: Any) -> Any:
    """The held-out run's provider settings: no retries, no repairs, no fallback, low reasoning."""
    return settings.model_copy(
        update={
            "llm_max_retries": 0,
            "llm_max_repair_attempts": 0,
            "llm_fallback_provider": "",
            "llm_reasoning_effort": "low",
        }
    )


def heldout_refusal(args: argparse.Namespace) -> str | None:
    """Why the held-out run may not start (``None`` if it may). Checked before any model loads."""
    if args.confirm_heldout != kn.HELDOUT_CONFIRMATION:
        return (
            "the held-out split is for one final, authorised evaluation; pass --confirm-heldout "
            "with the confirmation token"
        )
    if not os.environ.get("RUN_LIVE_GROQ_TESTS"):
        return "the held-out run spends Groq quota; set RUN_LIVE_GROQ_TESTS=1"
    return None


def preregister(settings: Any) -> dict[str, Any]:
    from app.evaluation.agentic import heldout as H

    model = settings.llm_model
    if not model:
        raise SystemExit("set LLM_MODEL (the model that will be used) before registering")
    body = H.preregistration(settings, model)
    return {"_filename": H.PREREGISTRATION.name, **body}


def heldout(
    args: argparse.Namespace, service: RetrievalService, session: Session, settings: Any
) -> dict[str, Any]:
    from app.agents.llm import build_llm_service
    from app.evaluation.agentic import heldout as H

    problems = H.preregistration_problems(settings)
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    live = live_settings(settings)
    if not live.llm_configured:
        raise SystemExit("refused: a Groq key and LLM_MODEL are required for the live rewriter")
    llm = H.BudgetedLLM(build_llm_service(live))
    report = H.run_experiment(
        service,
        session,
        llm,
        confirmation=args.confirm_heldout,
        weak_score_threshold=settings.knowledge_weak_score_threshold,
        min_distinct_docs=settings.knowledge_min_distinct_docs,
    )
    return {
        "_filename": "agentic_p2_adaptive_retrieval_heldout_v1.json",
        **stamp({"kind": "HELD-OUT, live Groq rewriter"}, service, settings),
        "model": llm.model,
        "preregistration_sha256": H.preregistration_sha256(),
        **report,
    }


COMMANDS: dict[str, Callable[..., dict[str, Any]]] = {
    "calibrate-dev": calibrate_dev,
    "retry-mocked-dev": retry_mocked_dev,
    "golden-regression": golden_regression,
    "heldout": heldout,
    "preregister": lambda *_a: {},
    "critic-preregister": lambda *_a: {},
    "critic-onoff": lambda *_a: {},
    "p5-preregister": lambda *_a: {},
    "p5-integrated": lambda *_a: {},
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.agentic", description=__doc__)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--confirm-heldout", default=None, help="the owner's confirmation token")
    parser.add_argument("--confirm-live", default=None, help="confirmation token for critic-onoff")
    parser.add_argument(
        "--confirm-heldout-mocked", default=None, help="owner token for p5-integrated"
    )
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
