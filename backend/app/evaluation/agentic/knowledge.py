"""Knowledge Agent evaluation tooling (docs/09 section 7.3, P2.2 / P2.4).

Three jobs, all on the *real* retrieval pipeline (no fake adapters; see ``app.evaluation.runner``):

* **Calibration (dev split only, no LLM):** for each development ticket-style query record the
  first pass's top cross-encoder score, distinct documents and whether an expected source was
  found, then sweep candidate thresholds for criteria W2/W3. A threshold is only reported as
  *supported* if it clears limits fixed **before** any data was looked at (:data:`RULES`).
  Otherwise the criterion stays OFF, which is the default.
* **Retry-path regression (scripted rewriter, no LLM):** force the one extra attempt for every
  query with a deterministic stand-in rewriter and merge it exactly as production does, to prove
  the refine path cannot lower Hit@5/MRR, cannot surface a forbidden source and cannot cross a
  tenant boundary. This measures the *mechanism*, not the quality of a language model's rewrites.
* **Held-out harness:** the same arms over the held-out split. It is built and unit-tested here
  but refuses to run without an explicit confirmation token, so it cannot be triggered by
  accident.

Nothing here writes a historical report: results go to new, uniquely named files and an existing
file is never replaced.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.agents.knowledge_agent import (
    assess_retrieval,
    merge_attempts,
    validate_rewrite,
)
from app.agents.nodes.retrieve import QUERY_CHARS, citations_from
from app.core.sanitize import bounded
from app.evaluation.agentic.manifest import ROOT, canonical_json_bytes, sha256_hex
from app.evaluation.dataset import GoldenQuery
from app.evaluation.metrics import hit_at_k, mean, reciprocal_rank
from app.evaluation.runner import EVAL_AS_OF
from app.rag.pipeline import RetrievalService
from app.schemas.agentic import QueryRewrite
from app.schemas.analysis import KnowledgeCitation
from app.seed import ids

TICKET_QUERIES = ROOT / "data" / "evaluation" / "agentic" / "retrieval_ticket_queries.json"
DEV, HELDOUT = "dev", "heldout"
TOP_K = 5  # production's RETRIEVAL_FINAL_TOP_K

#: What the owner must pass to run the held-out split. The held-out harness never runs without it.
HELDOUT_CONFIRMATION = "I-AUTHORISE-THE-HELDOUT-RUN"

#: Decision limits, fixed in advance (docs/09 section 7.3: "the smallest threshold that flags misses
#: with an acceptable false-retry rate"). A threshold failing any of them is not supported.
RULES: dict[str, float | int] = {
    "min_misses": 5,  # fewer first-pass misses than this cannot support any threshold
    "min_hits": 5,
    "min_miss_recall": 0.8,  # the threshold must flag at least this share of the misses...
    "max_false_retry_rate": 0.2,  # ...while flagging at most this share of the hits
}


class HeldoutLocked(PermissionError):
    """The held-out split was requested without the owner's explicit confirmation."""


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TicketQuery:
    id: str
    split: str
    category: str
    tenant: str
    integration_key: str | None
    product_version: str | None
    query: str
    expected: tuple[str, ...]
    acceptable: tuple[str, ...]
    forbidden: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.expected)


def dataset_sha256(path: Path = TICKET_QUERIES) -> str:
    return sha256_hex(canonical_json_bytes(json.loads(path.read_text(encoding="utf-8"))))


def load_ticket_queries(
    split: str, *, path: Path = TICKET_QUERIES, confirmation: str | None = None
) -> list[TicketQuery]:
    """The ticket-style queries of one split. ``heldout`` needs the owner's confirmation token."""
    if split not in (DEV, HELDOUT):
        raise ValueError(f"unknown split {split!r}")
    if split == HELDOUT and confirmation != HELDOUT_CONFIRMATION:
        raise HeldoutLocked("the held-out split is only read for one authorised final evaluation")
    raw = json.loads(path.read_text(encoding="utf-8"))["queries"]
    return [
        TicketQuery(
            id=r["id"],
            split=r["split"],
            category=r["category"],
            tenant=r["tenant"],
            integration_key=r.get("integration_key"),
            product_version=r.get("product_version"),
            query=r["query"],
            expected=tuple(r.get("expected_sources", [])),
            acceptable=tuple(r.get("acceptable_sources", [])),
            forbidden=tuple(r.get("forbidden_sources", [])),
        )
        for r in raw
        if r["split"] == split
    ]


def from_golden(queries: list[GoldenQuery]) -> list[TicketQuery]:
    """The existing 47-query golden set in the same shape (the retry-path regression guard)."""
    return [
        TicketQuery(
            id=g.id,
            split="golden",
            category=g.category,
            tenant=g.tenant,
            integration_key=g.integration_key,
            product_version=g.product_version,
            query=g.query,
            expected=tuple(g.expected_sources),
            acceptable=(),
            forbidden=tuple(g.must_not_retrieve),
        )
        for g in queries
    ]


# --------------------------------------------------------------------------------------------
# probing the real pipeline
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Probe:
    """One retrieval of one query with the production filters and ``final_top_k``."""

    query: TicketQuery
    citations: list[KnowledgeCitation]
    top_score: float | None
    score_kind: str | None
    distinct_docs: int
    sources: list[str] = field(default_factory=list)  # unique source IDs, rank order

    @property
    def hit(self) -> bool | None:
        return (
            None
            if not self.query.answerable
            else bool(set(self.query.expected) & set(self.sources))
        )


def _summarise(q: TicketQuery, citations: list[KnowledgeCitation]) -> Probe:
    kinds = {c.score_kind for c in citations}
    return Probe(
        query=q,
        citations=citations,
        top_score=max((c.score for c in citations), default=None),
        score_kind=next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else None),
        distinct_docs=len({c.document_id for c in citations}),
        sources=list(dict.fromkeys(c.source_id for c in citations)),
    )


def retrieve_citations(
    service: RetrievalService, session: Session, q: TicketQuery, text: str, tag: str
) -> list[KnowledgeCitation]:
    """One query with ``q``'s production filters (tenant, integration, version, clock, top-k)."""
    result = service.retrieve(
        session,
        ids.tenant_id(q.tenant),
        text,
        integration_key=q.integration_key,
        product_version=q.product_version,
        as_of=EVAL_AS_OF,
        final_top_k=TOP_K,
        query_id=f"{tag}-{q.id}",
    )
    return citations_from(result)


def probe_first_pass(service: RetrievalService, session: Session, q: TicketQuery) -> Probe:
    return _summarise(
        q, retrieve_citations(service, session, q, bounded(q.query, QUERY_CHARS), "p2-first")
    )


# --------------------------------------------------------------------------------------------
# scripted stand-in for the rewrite model (deterministic; NOT a measure of LLM quality)
# --------------------------------------------------------------------------------------------
_CODE = re.compile(r"\b(?:http_\d{3}|[a-z]+(?:_[a-z0-9]+)+)\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9-]{3,}")
_STOP = frozenset(
    [
        "that",
        "this",
        "with",
        "have",
        "from",
        "they",
        "them",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "about",
        "after",
        "before",
        "since",
        "there",
        "their",
        "what",
        "when",
        "which",
        "while",
        "your",
        "yours",
        "into",
        "over",
        "than",
        "then",
        "also",
        "just",
        "very",
        "some",
        "more",
        "most",
        "only",
        "our",
        "ours",
        "does",
        "doing",
        "done",
        "still",
        "keeps",
        "keep",
    ]
)


def scripted_rewrite(query: str) -> QueryRewrite:
    """USE_ERROR_CODES if the text names snake_case codes, else SIMPLIFY to its content words.

    It never looks at the expected sources: it is a function of the query text alone.
    """
    codes = list(dict.fromkeys(_CODE.findall(query.lower())))[:4]
    words = list(
        dict.fromkeys(
            w.lower() for w in _WORD.findall(query) if w.lower() not in _STOP and "_" not in w
        )
    )
    if codes:
        text, strategy = " ".join([*codes, *words[:6]]), "USE_ERROR_CODES"
    else:
        text, strategy = " ".join(words[:10]), "SIMPLIFY"
    return QueryRewrite(
        rewritten_query=text if len(text) >= 3 else "documentation",
        strategy=strategy,
        rationale="scripted stand-in for the model",
    )


Rewriter = Callable[[TicketQuery], QueryRewrite | None]


def scripted_rewriter(q: TicketQuery) -> QueryRewrite:
    """:func:`scripted_rewrite` as a :data:`Rewriter` (a function of the query text alone)."""
    return scripted_rewrite(q.query)


# --------------------------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------------------------
def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def _sweep(
    rows: list[Probe], values: Sequence[float], flagged: Callable[[Probe, float], bool]
) -> list[dict[str, Any]]:
    answerable = [p for p in rows if p.query.answerable]
    misses = [p for p in answerable if p.hit is False]
    hits = [p for p in answerable if p.hit is True]
    table = []
    for v in values:
        flagged_misses = sum(flagged(p, v) for p in misses)
        flagged_hits = sum(flagged(p, v) for p in hits)
        table.append(
            {
                "threshold": v,
                "flagged_total": sum(flagged(p, v) for p in rows),
                "miss_recall": _rate(flagged_misses, len(misses)),
                "false_retry_rate": _rate(flagged_hits, len(hits)),
            }
        )
    return table


def _supported(table: list[dict[str, Any]], n_misses: int, n_hits: int) -> dict[str, Any]:
    if n_misses < RULES["min_misses"]:
        return {
            "supported": None,
            "why": f"only {n_misses} first-pass misses (< {RULES['min_misses']})",
        }
    if n_hits < RULES["min_hits"]:
        return {"supported": None, "why": f"only {n_hits} first-pass hits (< {RULES['min_hits']})"}
    ok = [
        row
        for row in table
        if row["miss_recall"] is not None
        and row["miss_recall"] >= RULES["min_miss_recall"]
        and row["false_retry_rate"] is not None
        and row["false_retry_rate"] <= RULES["max_false_retry_rate"]
    ]
    if not ok:
        return {
            "supported": None,
            "why": "no threshold meets the pre-set recall/false-retry limits",
        }
    return {"supported": ok[0]["threshold"], "why": "smallest threshold meeting the pre-set limits"}


def calibrate(probes: list[Probe]) -> dict[str, Any]:
    """The dev-split calibration of W2 (top score) and W3 (distinct documents). Pure."""
    answerable = [p for p in probes if p.query.answerable]
    misses = [p for p in answerable if p.hit is False]
    hits = [p for p in answerable if p.hit is True]
    scored = [p for p in probes if p.top_score is not None and p.score_kind == "cross_encoder"]
    grid = sorted({round(p.top_score, 3) for p in scored if p.top_score is not None})
    w2_values = [round((a + b) / 2, 3) for a, b in zip(grid, grid[1:], strict=False)]
    w2 = _sweep(probes, w2_values, lambda p, v: p.top_score is not None and p.top_score < v)
    w3_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    w3 = _sweep(probes, w3_values, lambda p, v: p.distinct_docs < v)

    def spread(ps: list[Probe]) -> dict[str, float | int | None]:
        scores = [p.top_score for p in ps if p.top_score is not None]
        return {
            "n": len(ps),
            "min": min(scores, default=None),
            "median": statistics.median(scores) if scores else None,
            "max": max(scores, default=None),
        }

    return {
        "counts": {
            "queries": len(probes),
            "answerable": len(answerable),
            "unanswerable": len(probes) - len(answerable),
            "first_pass_hits": len(hits),
            "first_pass_misses": len(misses),
            "zero_result_queries": sum(not p.citations for p in probes),
        },
        "top_score_logits": {
            "hits": spread(hits),
            "misses": spread(misses),
            "unanswerable": spread([p for p in probes if not p.query.answerable]),
        },
        "w1_no_results": {
            "fires_on": [p.query.id for p in probes if not p.citations],
            "note": "W1 fires only when retrieval returns no chunk at all.",
        },
        "w2_low_top_score": {
            "sweep": w2,
            **_supported(w2, len(misses), len(hits)),
        },
        "w3_thin_coverage": {
            "sweep": w3,
            **_supported(w3, len(misses), len(hits)),
        },
        "rules": RULES,
        "queries": [
            {
                "id": p.query.id,
                "category": p.query.category,
                "answerable": p.query.answerable,
                "top_score": None if p.top_score is None else round(p.top_score, 3),
                "score_kind": p.score_kind,
                "distinct_docs": p.distinct_docs,
                "hit_at_5": p.hit,
                "top_sources": p.sources,
            }
            for p in probes
        ],
    }


# --------------------------------------------------------------------------------------------
# the retry path (scripted or live rewriter), scored
# --------------------------------------------------------------------------------------------
def _metrics(sources: list[str], q: TicketQuery) -> dict[str, Any]:
    return {
        "hit@5": None if not q.answerable else hit_at_k(sources, set(q.expected), TOP_K),
        "mrr": None if not q.answerable else reciprocal_rank(sources, set(q.expected)),
        "forbidden_in_top5": sorted(set(q.forbidden) & set(sources[:TOP_K])),
        "cross_tenant": sorted(_foreign(q.tenant, sources)),
    }


def _foreign(tenant: str, sources: list[str]) -> set[str]:
    """Source IDs that belong to another tenant's private documentation."""
    own = "NORTHSTAR-" if tenant == "tenant_northstar" else "ORBIT-"
    other = "ORBIT-" if own == "NORTHSTAR-" else "NORTHSTAR-"
    return {s for s in sources if s.startswith(other)}


def evaluate_retry_path(
    service: RetrievalService,
    session: Session,
    queries: list[TicketQuery],
    rewriter: Rewriter,
    *,
    weak_score_threshold: float | None = None,
    min_distinct_docs: int | None = None,
    force: bool,
) -> dict[str, Any]:
    """First pass vs first pass + the single retry, for every query.

    ``force=True`` retries *every* query (a stress test of the merge on healthy retrievals);
    ``force=False`` retries only queries the production assessment calls weak.
    """
    rows: list[dict[str, Any]] = []
    for q in queries:
        first = probe_first_pass(service, session, q)
        state = {
            "retrieved_chunks": [c.model_dump(mode="json") for c in first.citations],
            "retrieval_diagnostics": {"degraded": []},
        }
        assessment = assess_retrieval(
            state, weak_score_threshold=weak_score_threshold, min_distinct_docs=min_distinct_docs
        )
        row: dict[str, Any] = {
            "id": q.id,
            "category": q.category,
            "weak": assessment.weak,
            "criteria": list(assessment.criteria),
            "retried": False,
            "rewrite_outcome": None,
            "before": _metrics(first.sources, q),
        }
        if force or assessment.weak:
            tried = [bounded(q.query, QUERY_CHARS)]
            rewrite = rewriter(q)
            if rewrite is None:
                row["rewrite_outcome"] = "REWRITE_FAILED"
            else:
                clean, rejection = validate_rewrite(rewrite, tried)
                if clean is None:
                    row["rewrite_outcome"] = f"REWRITE_REJECTED:{rejection}"
                else:
                    second = retrieve_citations(service, session, q, clean, "p2-retry")
                    merged = merge_attempts(first.citations, second, TOP_K)
                    row.update(retried=True, rewrite_outcome="RETRIED", rewrite=clean)
                    after = list(dict.fromkeys(c.source_id for c in merged))
                    row["after"] = _metrics(after, q)
                    row["added_sources"] = [s for s in after if s not in first.sources]
        rows.append(row)
    return {"rows": rows, "summary": summarise_arm(rows)}


def summarise_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["before"]["hit@5"] is not None]
    retried = [r for r in rows if r["retried"]]
    ans_retried = [r for r in retried if r["before"]["hit@5"] is not None]

    def m(rs: list[dict[str, Any]], key: str, side: str) -> float | None:
        vals = [r[side][key] for r in rs if r[side][key] is not None]
        return None if not vals else round(float(mean(vals) or 0.0), 4)

    both = list(ans_retried)
    worse = [r["id"] for r in both if r["after"]["hit@5"] < r["before"]["hit@5"]]
    better = [r["id"] for r in both if r["after"]["hit@5"] > r["before"]["hit@5"]]
    mrr_worse = [r["id"] for r in both if r["after"]["mrr"] < r["before"]["mrr"] - 1e-12]
    return {
        "queries": len(rows),
        "answerable": len(answerable),
        "weak_by_assessment": sum(r["weak"] for r in rows),
        "retries_performed": len(retried),
        "retry_rate": _rate(len(retried), len(rows)),
        "rewrite_failed_or_rejected": sum(
            1 for r in rows if r["rewrite_outcome"] not in (None, "RETRIED")
        ),
        "first_pass": {
            "hit@5": m(answerable, "hit@5", "before"),
            "mrr": m(answerable, "mrr", "before"),
        },
        "retried_subset": {
            "n_answerable": len(ans_retried),
            "before_hit@5": m(ans_retried, "hit@5", "before"),
            "after_hit@5": m(ans_retried, "hit@5", "after"),
            "before_mrr": m(ans_retried, "mrr", "before"),
            "after_mrr": m(ans_retried, "mrr", "after"),
            "hit_improved": better,
            "hit_lowered": worse,
            "mrr_lowered": mrr_worse,
        },
        "forbidden_violations_before": sum(bool(r["before"]["forbidden_in_top5"]) for r in rows),
        "forbidden_violations_after": sum(bool(r["after"]["forbidden_in_top5"]) for r in retried),
        "cross_tenant_before": sum(bool(r["before"]["cross_tenant"]) for r in rows),
        "cross_tenant_after": sum(bool(r["after"]["cross_tenant"]) for r in retried),
    }


__all__ = [
    "DEV",
    "HELDOUT",
    "HELDOUT_CONFIRMATION",
    "RULES",
    "TOP_K",
    "HeldoutLocked",
    "Probe",
    "TicketQuery",
    "calibrate",
    "evaluate_retry_path",
    "from_golden",
    "load_ticket_queries",
    "probe_first_pass",
    "scripted_rewrite",
    "scripted_rewriter",
    "summarise_arm",
]
