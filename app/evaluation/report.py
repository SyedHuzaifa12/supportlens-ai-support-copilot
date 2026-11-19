"""Render an evaluation result (the JSON dict built by ``__main__``) as a Markdown report."""

from __future__ import annotations

from typing import Any

from app.evaluation.runner import KS, SYSTEMS

LABELS = {
    "dense_only": "Dense only (pgvector cosine)",
    "bm25_only": "BM25 only",
    "rrf": "Hybrid: RRF fusion",
    "rrf_rerank": "Hybrid + cross-encoder rerank (production)",
}


def _f(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    agg, env, corpus = report["aggregate"], report["environment"], report["corpus"]
    out: list[str] = ["# Day 2 - Retrieval evaluation report", ""]

    out += [
        f"Generated: {report['generated_at']}  ",
        f"Dataset: `{env['dataset_path']}` - {agg['queries']} queries "
        f"({agg['answerable']} answerable, {agg['queries'] - agg['answerable']} with no relevant "
        f"document), sha256 `{env['dataset_sha256'][:16]}...`",
        "",
        "## 1. Setup",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Embedding model | `{env['embedding']['model']}` @ `{env['embedding']['revision']}` "
        f"({env['embedding']['dimension']} dims, CPU) |",
        f"| Reranker model | `{env['reranker']['model']}` @ `{env['reranker']['revision']}` (CPU) |",
        f"| Corpus | {corpus['documents']} documents, {corpus['chunks']} chunks "
        f"(chunk tokens min/mean/max {corpus['chunk_tokens']['min']}/"
        f"{corpus['chunk_tokens']['mean']}/{corpus['chunk_tokens']['max']}) |",
        f"| Chunking | structure-aware, {env['settings']['chunk_size_tokens']} tokens / "
        f"{env['settings']['chunk_overlap_tokens']} overlap |",
        f"| Retrieval | dense top {env['settings']['dense_top_k']} + BM25 top "
        f"{env['settings']['bm25_top_k']} -> RRF (k={env['settings']['rrf_k']}) -> rerank top "
        f"{env['settings']['reranker_candidate_top_n']} |",
        f"| Evaluated at | final top {env['settings']['eval_final_top_k']} chunks "
        f"(production default {env['settings']['production_final_top_k']}); "
        f"as-of {env['settings']['eval_as_of']} |",
        f"| Cold start (first query incl. model load) | {_f(env['cold_start_ms'], 0)} ms |",
        "",
        "## 2. Quality gates",
        "",
        "| Gate | Value | Result |",
        "|---|---|---|",
    ]
    for g in report["gates"]:
        out.append(
            f"| {g['gate']} | {_f(g['value']) if isinstance(g['value'], float) else g['value']} | {'PASS' if g['passed'] else '**FAIL**'} |"
        )
    out += [
        "",
        f"Overall: **{'ALL GATES PASSED' if all(g['passed'] for g in report['gates']) else 'GATES NOT MET'}**",
        "",
    ]

    out += [
        "## 3. System comparison (answerable queries only)",
        "",
        "Document-level metrics; relevance is binary. Higher is better.",
        "",
        "| System | "
        + " | ".join(f"Hit@{k}" for k in KS)
        + " | Recall@5 | MRR | nDCG@5 | Section hit@5 |",
        "|---|" + "---|" * (len(KS) + 4),
    ]
    for s in SYSTEMS:
        m = agg["systems"][s]
        out.append(
            f"| {LABELS[s]} | "
            + " | ".join(_f(m[f"hit@{k}"]) for k in KS)
            + f" | {_f(m['recall@5'])} | {_f(m['mrr'])} | {_f(m['ndcg@5'])} | "
            f"{_f(m['section_hit@5'])} (n={m['section_queries']}) |"
        )
    rc = agg["rerank_rank_changes"]
    out += [
        "",
        f"Effect of the cross-encoder vs plain RRF on the rank of the first relevant document: "
        f"improved on {rc['improved']}, worsened on {rc['worsened']}, unchanged on {rc['unchanged']} "
        "queries.",
        "",
        "## 4. By category (Hit@3)",
        "",
        "| Category | Queries | Answerable | "
        + " | ".join(s for s in SYSTEMS)
        + " | MRR (rerank) |",
        "|---|---|---|" + "---|" * (len(SYSTEMS) + 1),
    ]
    for cat, c in agg["by_category"].items():
        out.append(
            f"| {cat} | {c['queries']} | {c['answerable']} | "
            + " | ".join(_f(c[f"{s}_hit@3"]) for s in SYSTEMS)
            + f" | {_f(c['rrf_rerank_mrr'])} |"
        )

    out += [
        "",
        "## 5. Safety / exclusion rules",
        "",
        "Every query lists sources that must never be returned (other tenants' private documents, "
        "superseded versions, not-yet-effective releases).",
        "",
        "| System | Queries with a forbidden source in the top 5 |",
        "|---|---|",
    ]
    for s in SYSTEMS:
        out.append(f"| {LABELS[s]} | {agg['systems'][s]['forbidden_violations_top5']} |")
    out += [
        "",
        f"Forbidden source at *any* stage (dense, BM25, fusion, final, evidence): "
        f"**{agg['forbidden_anywhere_violations']}** queries.",
        "",
    ]

    sc = agg["top_rerank_score"]
    out += [
        "## 6. Does the reranker score separate answerable from unanswerable queries?",
        "",
        "| Queries | n | min | mean | max |",
        "|---|---|---|---|---|",
        f"| answerable | {sc['answerable']['n']} | {_f(sc['answerable']['min'], 2)} | {_f(sc['answerable']['mean'], 2)} | {_f(sc['answerable']['max'], 2)} |",
        f"| no relevant document | {sc['unanswerable']['n']} | {_f(sc['unanswerable']['min'], 2)} | {_f(sc['unanswerable']['mean'], 2)} | {_f(sc['unanswerable']['max'], 2)} |",
        "",
        "Top cross-encoder logit of the final ranking. This is informative only: the sample is "
        "small, and no abstention threshold is applied at this stage (that is Day 3's decision).",
        "",
        "## 7. Latency (end-to-end retrieval per query, warm)",
        "",
        f"p50 {_f(agg['latency_ms']['p50'], 0)} ms | p95 {_f(agg['latency_ms']['p95'], 0)} ms | "
        f"max {_f(agg['latency_ms']['max'], 0)} ms | mean {_f(agg['latency_ms']['mean'], 0)} ms "
        "(CPU only, includes query embedding, BM25, RRF and cross-encoder scoring).",
        "",
        "## 8. Answerable queries whose relevant document is NOT in the final top 5",
        "",
    ]
    if agg["failures_top5"]:
        out += [
            "| ID | Category | Query | Expected | Hybrid+rerank returned | Dense returned | BM25 returned |",
            "|---|---|---|---|---|---|---|",
        ]
        for f in agg["failures_top5"]:
            out.append(
                f"| {f['id']} | {f['category']} | {f['query']} | {', '.join(f['expected'])} | "
                f"{', '.join(f['got'])} | {', '.join(f['dense_got'])} | {', '.join(f['bm25_got'])} |"
            )
    else:
        out.append("None: every answerable query had a relevant document in the final top 5.")

    out += [
        "",
        "## 9. Limitations (read before trusting these numbers)",
        "",
        "- **Small, synthetic, in-domain.** 15 documents and "
        f"{agg['queries']} queries. Metrics on a corpus this small are easy to saturate and carry "
        "wide uncertainty: one query is worth ~2.5 percentage points.",
        "- **Author bias.** The queries were written by the same team that wrote the documents, so "
        "they are friendlier than real customer tickets. Treat the absolute numbers as an upper "
        "bound, and the *relative* comparison between systems as the useful signal.",
        "- **Fixed before running.** The dataset was written before any model was evaluated and has "
        "not been edited to improve results.",
        "- **Binary, document-level relevance.** A document is relevant if it contains the answer; "
        "partial relevance is not graded. Section hit@5 is a stricter, chunk-level check.",
        "- **Eligibility is part of the system.** Tenant, status, date, version and integration "
        "filters are applied before ranking; some queries are *designed* to have no relevant "
        "document because the only matching text is ineligible.",
        "- **No end-to-end answer quality.** This measures retrieval only; diagnosis, drafting and "
        "citation faithfulness are later days.",
        "",
    ]
    return "\n".join(out)
