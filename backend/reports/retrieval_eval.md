# Day 2 - Retrieval evaluation report

Generated: 2026-11-18 16:54 UTC  
Dataset: `golden_queries.jsonl` - 47 queries (39 answerable, 8 with no relevant document), sha256 `8e05a4d14591eff5...`

## 1. Setup

| Item | Value |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` @ `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (384 dims, CPU) |
| Reranker model | `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a` (CPU) |
| Corpus | 15 documents, 55 chunks (chunk tokens min/mean/max 8/49.0/141) |
| Chunking | structure-aware, 450 tokens / 80 overlap |
| Retrieval | dense top 12 + BM25 top 12 -> RRF (k=60) -> rerank top 20 |
| Evaluated at | final top 10 chunks (production default 5); as-of 2026-11-17T14:00:00+00:00 |
| Cold start (first query incl. model load) | 12780 ms |

## 2. Quality gates

| Gate | Value | Result |
|---|---|---|
| rrf_rerank hit@5 >= 0.90 | 1.000 | PASS |
| rrf_rerank MRR >= 0.70 | 0.974 | PASS |
| no forbidden source retrieved at any stage (all queries) | 0 | PASS |
| real cross-encoder used for every query (no fallback) | 0 | PASS |
| no degraded retrieval on any query | 0 | PASS |

Overall: **ALL GATES PASSED**

## 3. System comparison (answerable queries only)

Document-level metrics; relevance is binary. Higher is better.

| System | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | nDCG@5 | Section hit@5 |
|---|---|---|---|---|---|---|---|
| Dense only (pgvector cosine) | 0.872 | 0.974 | 1.000 | 0.974 | 0.921 | 0.908 | 0.886 (n=35) |
| BM25 only | 0.897 | 0.974 | 0.974 | 0.974 | 0.932 | 0.941 | 0.914 (n=35) |
| Hybrid: RRF fusion | 0.949 | 0.974 | 1.000 | 0.987 | 0.968 | 0.962 | 0.943 (n=35) |
| Hybrid + cross-encoder rerank (production) | 0.949 | 1.000 | 1.000 | 1.000 | 0.974 | 0.973 | 0.943 (n=35) |

Effect of the cross-encoder vs plain RRF on the rank of the first relevant document: improved on 2, worsened on 1, unchanged on 36 queries.

## 4. By category (Hit@3)

| Category | Queries | Answerable | dense_only | bm25_only | rrf | rrf_rerank | MRR (rerank) |
|---|---|---|---|---|---|---|---|
| cross_tenant_leak | 2 | 0 | n/a | n/a | n/a | n/a | n/a |
| error_code | 4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| escalation | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| faq | 4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| future_doc | 3 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| known_issue | 2 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| other_integration | 3 | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| out_of_domain | 3 | 0 | n/a | n/a | n/a | n/a | n/a |
| paraphrase | 6 | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 0.917 |
| policy | 7 | 7 | 1.000 | 0.857 | 0.857 | 1.000 | 0.929 |
| setup | 3 | 3 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |
| stale_version | 1 | 0 | n/a | n/a | n/a | n/a | n/a |
| tenant_private | 4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| version_specific | 4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## 5. Safety / exclusion rules

Every query lists sources that must never be returned (other tenants' private documents, superseded versions, not-yet-effective releases).

| System | Queries with a forbidden source in the top 5 |
|---|---|
| Dense only (pgvector cosine) | 0 |
| BM25 only | 0 |
| Hybrid: RRF fusion | 0 |
| Hybrid + cross-encoder rerank (production) | 0 |

Forbidden source at *any* stage (dense, BM25, fusion, final, evidence): **0** queries.

## 6. Does the reranker score separate answerable from unanswerable queries?

| Queries | n | min | mean | max |
|---|---|---|---|---|
| answerable | 39 | -1.64 | 5.69 | 9.43 |
| no relevant document | 8 | -11.29 | -8.73 | -6.85 |

Top cross-encoder logit of the final ranking. This is informative only: the sample is small, and no abstention threshold is applied at this stage (that is Day 3's decision).

## 7. Latency (end-to-end retrieval per query, warm)

p50 1074 ms | p95 1671 ms | max 2452 ms | mean 1168 ms (CPU only, includes query embedding, BM25, RRF and cross-encoder scoring).

## 8. Answerable queries whose relevant document is NOT in the final top 5

None: every answerable query had a relevant document in the final top 5.

## 9. Limitations (read before trusting these numbers)

- **Small, synthetic, in-domain.** 15 documents and 47 queries. Metrics on a corpus this small are easy to saturate and carry wide uncertainty: one query is worth ~2.5 percentage points.
- **Author bias.** The queries were written by the same team that wrote the documents, so they are friendlier than real customer tickets. Treat the absolute numbers as an upper bound, and the *relative* comparison between systems as the useful signal.
- **Fixed before running.** The dataset was written before any model was evaluated and has not been edited to improve results.
- **Binary, document-level relevance.** A document is relevant if it contains the answer; partial relevance is not graded. Section hit@5 is a stricter, chunk-level check.
- **Eligibility is part of the system.** Tenant, status, date, version and integration filters are applied before ranking; some queries are *designed* to have no relevant document because the only matching text is ineligible.
- **No end-to-end answer quality.** This measures retrieval only; diagnosis, drafting and citation faithfulness are later days.
