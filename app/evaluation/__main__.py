"""``python -m app.evaluation [--output-dir DIR] [--dataset PATH]``

Runs the golden dataset against the real models and the ingested corpus, then writes
``retrieval_eval.json`` and ``retrieval_eval.md`` to ``--output-dir`` (default ``reports``).

Prerequisites (each failure prints the exact command to run):
    python -m app.rag.models prefetch      # models in the local HF cache
    python -m app.seed                     # documents registered
    python -m app.rag.ingestion            # chunked and embedded by the real model
Exit code is 0 only if every quality gate passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import DocumentChunk, KnowledgeDocument
from app.db.session import create_db_engine, create_session_factory
from app.evaluation.dataset import (
    DEFAULT_DATASET,
    dataset_sha256,
    load_dataset,
    validate_against_corpus,
)
from app.evaluation.report import render_markdown
from app.evaluation.runner import (
    EVAL_AS_OF,
    EvaluationInvalid,
    aggregate,
    check_corpus_embedded_by,
    evaluate_gates,
    run_queries,
    score_run,
    settings_snapshot,
)
from app.rag.factory import build_retrieval_service
from app.rag.models import ModelUnavailableError
from app.seed import ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the golden dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING")
    queries = load_dataset(args.dataset)
    problems = validate_against_corpus(queries)
    if problems:
        print(json.dumps({"status": "failed", "dataset_problems": problems}, indent=2))
        return 1

    engine = create_db_engine(settings)
    try:
        service = build_retrieval_service(settings)
        embedder_identity = (
            service.embedder.identity
        )  # fails fast, with the prefetch hint, if not cached
        with create_session_factory(engine)() as session:
            check_corpus_embedded_by(session, embedder_identity.id)
            docs = session.execute(
                select(func.count())
                .select_from(KnowledgeDocument)
                .where(KnowledgeDocument.ingestion_status == "ingested")
            ).scalar_one()
            tokens = session.execute(
                select(
                    func.count(),
                    func.min(DocumentChunk.token_count),
                    func.avg(DocumentChunk.token_count),
                    func.max(DocumentChunk.token_count),
                )
            ).one()

            # cold start: the first call loads both models from the cache
            started = time.perf_counter()
            warm = service.retrieve(
                session,
                ids.tenant_id(queries[0].tenant),
                queries[0].query,
                as_of=EVAL_AS_OF,
            )
            cold_ms = (time.perf_counter() - started) * 1000
            runs = run_queries(service, session, queries)
    except (ModelUnavailableError, EvaluationInvalid) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    finally:
        engine.dispose()

    scored = [score_run(r) for r in runs]
    aggregated = aggregate(scored)
    gates = evaluate_gates(aggregated)
    reranker_id = warm.diagnostics
    report = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "environment": {
            "dataset_path": str(args.dataset.name),
            "dataset_sha256": dataset_sha256(args.dataset),
            "embedding": {
                "model": embedder_identity.model,
                "revision": embedder_identity.revision,
                "dimension": embedder_identity.dimension,
            },
            "reranker": {
                "model": reranker_id.reranker_model,
                "revision": reranker_id.reranker_revision,
            },
            "settings": settings_snapshot(settings),
            "cold_start_ms": cold_ms,
        },
        "corpus": {
            "documents": docs,
            "chunks": tokens[0],
            "chunk_tokens": {
                "min": tokens[1],
                "mean": round(float(tokens[2]), 1),
                "max": tokens[3],
            },
        },
        "aggregate": aggregated,
        "gates": gates,
        "queries": scored,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "retrieval_eval.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (args.output_dir / "retrieval_eval.md").write_text(render_markdown(report), encoding="utf-8")

    summary = {
        "status": "ok" if all(g["passed"] for g in gates) else "gates_not_met",
        "gates": gates,
        "systems": {
            s: {k: v for k, v in m.items() if k in ("hit@1", "hit@3", "hit@5", "mrr", "ndcg@5")}
            for s, m in aggregated["systems"].items()
        },
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0 if all(g["passed"] for g in gates) else 2


if __name__ == "__main__":
    sys.exit(main())
