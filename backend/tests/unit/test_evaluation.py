"""Evaluation metrics (hand-computed), dataset validation and report rendering."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.evaluation.dataset import (
    DEFAULT_DATASET,
    DatasetError,
    GoldenQuery,
    load_dataset,
    validate_against_corpus,
)
from app.evaluation.metrics import (
    hit_at_k,
    leaf_heading,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    section_hit_at_k,
    unique_in_order,
)

REL = {"A", "B"}


def test_unique_in_order_keeps_first_occurrence() -> None:
    assert unique_in_order(["x", "y", "x", "z", "y"]) == ["x", "y", "z"]


def test_hit_and_recall() -> None:
    ranked = ["C", "A", "D", "B"]
    assert hit_at_k(ranked, REL, 1) == 0.0 and hit_at_k(ranked, REL, 2) == 1.0
    assert recall_at_k(ranked, REL, 2) == 0.5 and recall_at_k(ranked, REL, 4) == 1.0
    assert hit_at_k(ranked, set(), 5) == 0.0 and recall_at_k(ranked, set(), 5) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["C", "A"], REL) == 0.5
    assert reciprocal_rank(["A"], REL) == 1.0
    assert reciprocal_rank(["C", "D"], REL) == 0.0
    assert reciprocal_rank([], REL) == 0.0


def test_ndcg_hand_computed() -> None:
    # ranked C,A,D,B ; relevant A (pos 2), B (pos 4) ; DCG = 1/log2(3) + 1/log2(5)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["C", "A", "D", "B"], REL, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["A", "B"], REL, 5) == pytest.approx(1.0)  # perfect
    assert ndcg_at_k(["C", "D"], REL, 5) == 0.0
    assert ndcg_at_k(["A"], REL, 5) == pytest.approx(1.0 / (1 + 1 / math.log2(3)))


def test_ndcg_k_truncates_both_dcg_and_ideal() -> None:
    assert ndcg_at_k(["C", "A", "B"], REL, 1) == 0.0
    assert ndcg_at_k(["A", "C", "B"], REL, 1) == pytest.approx(1.0)  # ideal@1 has one item


def test_section_hit_uses_leaf_heading_and_source() -> None:
    chunks = [("D1", "Doc > Cause"), ("D1", "Doc > Resolution"), ("D2", "Other > Resolution")]
    assert section_hit_at_k(chunks, [("D1", "Resolution")], 1) == 0.0
    assert section_hit_at_k(chunks, [("D1", "Resolution")], 2) == 1.0
    assert section_hit_at_k(chunks, [("D3", "Resolution")], 3) == 0.0  # right heading, wrong doc
    assert section_hit_at_k(chunks, [], 3) == 0.0
    assert leaf_heading("A > B > C") == "C" and leaf_heading(None) == ""


def test_mean_and_percentile() -> None:
    assert mean([1, 2, 3]) == 2 and mean([]) is None
    data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(data, 50) == 50 and percentile(data, 95) == 100 and percentile(data, 10) == 10
    assert percentile([], 50) is None and percentile([7], 95) == 7


# -- dataset -------------------------------------------------------------------------------------
def test_golden_dataset_loads_and_is_consistent_with_the_corpus() -> None:
    queries = load_dataset()
    assert len(queries) >= 40
    assert validate_against_corpus(queries) == []
    assert len({q.id for q in queries}) == len(queries)


def test_golden_dataset_covers_the_required_scenarios() -> None:
    cats = {q.category for q in load_dataset()}
    assert {
        "error_code",
        "paraphrase",
        "tenant_private",
        "cross_tenant_leak",
        "future_doc",
        "stale_version",
        "out_of_domain",
        "other_integration",
        "policy",
    } <= cats
    queries = load_dataset()
    assert any(not q.answerable for q in queries)  # negatives exist
    assert {q.tenant for q in queries} == {"tenant_northstar", "tenant_orbit"}
    assert sum(1 for q in queries if q.must_not_retrieve) >= 10


def test_query_cannot_expect_and_forbid_the_same_source() -> None:
    with pytest.raises(ValueError, match="both expected and forbidden"):
        GoldenQuery(
            id="x",
            category="c",
            query="abc",
            tenant="t",
            expected_sources=["A"],
            must_not_retrieve=["A"],
        )


def test_expected_section_must_belong_to_an_expected_source() -> None:
    with pytest.raises(ValueError, match="non-expected source"):
        GoldenQuery(
            id="x",
            category="c",
            query="abc",
            tenant="t",
            expected_sources=["A"],
            expected_sections=[{"source": "B", "section": "S"}],
        )  # type: ignore[list-item]


def test_corpus_validation_reports_unknown_sources_tenants_and_headings() -> None:
    bad = [
        GoldenQuery(
            id="b1", category="c", query="abc", tenant="tenant_nope", expected_sources=["NOPE-1"]
        ),
        GoldenQuery(
            id="b2",
            category="c",
            query="abc",
            tenant="tenant_orbit",
            expected_sources=["KB-RUNBOOK-AUTH-001"],
            expected_sections=[{"source": "KB-RUNBOOK-AUTH-001", "section": "No Such Heading"}],
        ),  # type: ignore[list-item]
    ]
    problems = " | ".join(validate_against_corpus(bad))
    assert "unknown tenant tenant_nope" in problems and "unknown source NOPE-1" in problems
    assert "'No Such Heading' not found" in problems


def test_loader_rejects_bad_lines_duplicates_and_empty(tmp_path: Path) -> None:
    good = {"id": "a", "category": "c", "query": "some query", "tenant": "t"}
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(p)
    p.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"d\.jsonl:1"):
        load_dataset(p)
    p.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(p)
    p.write_text(json.dumps({**good, "surprise": 1}) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError):  # unknown fields are rejected, not ignored
        load_dataset(p)


def test_dataset_file_is_where_the_docker_image_expects_it() -> None:
    assert DEFAULT_DATASET.name == "golden_queries.jsonl" and DEFAULT_DATASET.exists()


def test_aggregate_and_report_render_on_synthetic_scores() -> None:
    from app.evaluation.report import render_markdown
    from app.evaluation.runner import SYSTEMS, aggregate, evaluate_gates

    def system(hit: float, docs: list[str]) -> dict:
        return {
            "top_docs": docs,
            **{f"hit@{k}": hit for k in (1, 3, 5)},
            **{f"recall@{k}": hit for k in (1, 3, 5)},
            "mrr": hit,
            "ndcg@5": hit,
            "section_hit@5": hit,
            "forbidden_in_top5": [],
        }

    def row(i: str, answerable: bool, hit: float) -> dict:
        return {
            "id": i,
            "category": "faq" if answerable else "out_of_domain",
            "answerable": answerable,
            "query": "q",
            "tenant": "t",
            "expected_sources": ["A"] if answerable else [],
            "must_not_retrieve": [],
            "forbidden_anywhere": [],
            "retrieval_mode": "hybrid",
            "reranker_mode": "cross_encoder",
            "degraded": [],
            "top_rerank_score": 1.5,
            "top_rrf_score": 0.03,
            "final_sections": [],
            "latency_ms": 100.0,
            "stage_latency_ms": {},
            "systems": {s: system(hit, ["A"] if hit else ["Z"]) for s in SYSTEMS},
        }

    scored = [row("1", True, 1.0), row("2", True, 0.0), row("3", False, 0.0)]
    agg = aggregate(scored)
    assert agg["answerable"] == 2 and agg["systems"]["rrf_rerank"]["hit@5"] == 0.5
    assert [f["id"] for f in agg["failures_top5"]] == ["2"]
    gates = evaluate_gates(agg)
    assert not next(g for g in gates if "hit@5" in g["gate"])["passed"]  # 0.5 < 0.90
    report = {
        "generated_at": "now",
        "aggregate": agg,
        "gates": gates,
        "environment": {
            "dataset_path": "d",
            "dataset_sha256": "0" * 64,
            "embedding": {"model": "m", "revision": "r", "dimension": 384},
            "reranker": {"model": "m", "revision": "r"},
            "cold_start_ms": 1.0,
            "settings": {
                "chunk_size_tokens": 450,
                "chunk_overlap_tokens": 80,
                "dense_top_k": 12,
                "bm25_top_k": 12,
                "rrf_k": 60,
                "reranker_candidate_top_n": 20,
                "eval_final_top_k": 10,
                "production_final_top_k": 5,
                "eval_as_of": "x",
            },
        },
        "corpus": {
            "documents": 15,
            "chunks": 60,
            "chunk_tokens": {"min": 1, "mean": 2.0, "max": 3},
        },
    }
    md = render_markdown(report)
    assert "GATES NOT MET" in md and "Limitations" in md and "| 2 | faq |" in md
