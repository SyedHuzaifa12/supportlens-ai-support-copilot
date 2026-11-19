# SupportLens — Day 2: Advanced Production RAG Engine

> **Purpose:** This is the execution prompt for Claude Code's Day 2 implementation. Read and follow this file in the existing SupportLens repository. The four original project documents remain the product and architecture source of truth; this file defines the detailed Day 2 execution instructions.
>
> **Scope:** Implement Day 2 only. Do not start LangGraph multi-agent orchestration, the UI, or Day 3–5 work.

---

## Role and objective

Act as a Senior AI Engineer, RAG Architect, and Production Backend Engineer.

Day 1 has been completed. Your responsibility is to implement a robust, independently testable, production-minded Advanced RAG pipeline with correct retrieval algorithms, tenant isolation, evaluation, reproducibility, and operational diagnostics.

Do not build a basic PDF chatbot or a simple vector-search wrapper. Do not add complexity merely to make the architecture look sophisticated.

## 1. Inspect and verify Day 1 before changing code

Before modifying anything:

1. Read all four original specifications completely:
   - `docs/01_PRD.md`
   - `docs/02_SYSTEM_ARCHITECTURE.md`
   - `docs/03_TECHNICAL_SPECIFICATION.md`
   - `docs/04_IMPLEMENTATION_PLAN.md`
2. Read this Day 2 execution document completely.
3. Inspect the existing repository and review:
   - SQLAlchemy models and Alembic migrations.
   - Database repositories and services.
   - Document metadata/front-matter parser.
   - Shared SHA-256 hash implementation.
   - `visible_to()` tenant-visibility helper.
   - Seed documents and manifests.
   - Docker Compose configuration.
   - Environment configuration and dependency lockfiles.
   - Existing tests and test fixtures.
4. Run the existing test suite, Ruff, formatting checks, and mypy before implementation. Verify migration status and seeded documents.
5. Independently verify the Day 1 report's claims. Do not assume previous test results still hold.

### Preservation rules

- Do not recreate the database schema unnecessarily.
- Do not remove or rewrite existing seed data.
- Do not weaken or bypass tenant-isolation controls.
- Reuse the existing parser, hash utility, and `visible_to()` implementation.
- Do not overwrite `.env` or real local configuration.
- Do not delete existing Docker volumes.
- Do not stop, reconfigure, or interfere with other project containers.
- Preserve configurable host ports.
- Avoid unrelated dependency upgrades.
- If a Day 1 regression is found, investigate and fix it before continuing; explain the change.

## 2. Day 2 scope and target pipeline

Implement this complete pipeline:

**Document ingestion → metadata extraction → structure-aware chunking → embedding generation → pgvector persistence → dense retrieval + BM25 retrieval → Reciprocal Rank Fusion → cross-encoder reranking → evidence selection → citation construction.**

The RAG service must be independently testable without LangGraph or an LLM. Do not implement Day 3 agents, workflow orchestration, or the user interface in this milestone.

## 3. Embedding and reranking models

Use the model configuration specified in the existing technical specification, subject to compatibility checks with the existing schema:

- Embedding model: `BAAI/bge-small-en-v1.5`
- Expected embedding dimension: `384`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

The existing pgvector column is `vector(384)`. Do not silently change its dimension. Validate the actual embedding output dimension before persistence.

### Model download and cache strategy

Do not download models during Docker image build.

Instead:

1. Use a persistent Hugging Face cache directory.
2. Mount it as a persistent Docker named volume.
3. Configure `HF_HOME` consistently across the API container and model initialization code.
4. Provide an explicit model prefetch/initialization command.
5. Download each model once and reuse cached files after container restarts.
6. Never download or instantiate models for each API request.
7. Record model name, resolved revision, and embedding dimension in diagnostics.
8. Pin model revisions where practical and document the resolved versions.
9. Fail clearly when a required model cannot initialize.
10. Make reranking configurable. When disabled or unavailable, return the RRF ranking and clearly identify the fallback in diagnostics.

Use lazy initialization or an explicit preload step with thread-safe model caching. Keep non-RAG API operations usable when optional models have not been initialized.

Provide documented commands to prefetch models and verify model availability. Do not put model binaries in Git.

## 4. Document ingestion engine

Implement ingestion for Markdown and plain-text documents. Reuse the Day 1 front-matter parser and metadata infrastructure.

Required capabilities:

- Document parsing and metadata extraction.
- Heading/section preservation.
- Whitespace normalization.
- Structure-aware chunking.
- Configurable chunk size and overlap.
- Deterministic chunk identity.
- SHA-256 content hashing using the existing shared utility.
- Duplicate detection.
- Document-version handling.
- Embedding generation and pgvector persistence.
- Ingestion failure tracking.
- Safe re-ingestion.

Initial chunking defaults:

- Chunk size: approximately 450 tokens.
- Overlap: approximately 80 tokens.

Chunk by heading and section first, then apply recursive splitting when a section exceeds the configured size. Use a tokenizer appropriate to the embedding model and document the token-counting method.

Preserve the following metadata where available:

- Document ID and source ID.
- Section heading path.
- Document title and type.
- Integration key.
- Product version.
- Effective dates.
- Tenant and visibility information.
- Content hash and document version/status.

Never combine content from different tenants or unrelated document sections in one chunk.

Repeated ingestion of unchanged documents must not create duplicate chunks or unnecessary embedding work. When a document changes, update or version its chunks correctly and ensure stale/superseded chunks cannot appear as active evidence.

Use transactions where practical. A parser, embedding, or persistence failure must not leave a partially active or inconsistent document state. Record useful ingestion errors without logging secrets or unnecessary PII.

PDF ingestion is optional P1 work. Do not delay or compromise the Markdown/text pipeline to add PDF support.

## 5. Advanced hybrid retrieval

Keep retrieval stages in separate, independently testable modules/services. Do not create one oversized retrieval function.

### 5A. Query preparation

Accept:

- Original support query.
- Tenant context injected by the backend.
- Optional integration filter.
- Optional product-version filter.
- Optional document-type filters.

The retrieval service must not trust tenant IDs, access controls, or authorization filters generated by an LLM. Tenant context must come from the authenticated/server-controlled request context.

Keep transformations deterministic or bounded. Do not add a second LLM dependency merely to perform Day 2 query rewriting.

### 5B. Dense vector retrieval

Implement semantic search with pgvector.

Requirements:

- Embed the query using the same model and compatible encoding settings used during ingestion.
- Use the documented cosine-similarity/distance metric consistently.
- Enforce tenant/global visibility and document eligibility in the database retrieval path.
- Apply integration and product-version filters where applicable.
- Respect effective dates and active/superseded status.
- Return the configured top-K candidates.
- Preserve similarity/distance diagnostics.
- Validate embedding dimensions.

Initial dense retrieval top-K: `12`.

Do not retrieve inaccessible candidates and rely on a later presentation-layer filter to hide them.

### 5C. Genuine BM25 lexical retrieval

Implement genuine BM25 using `rank_bm25` or another explicitly documented BM25 implementation approved by the technical specification.

Do not substitute PostgreSQL `ts_rank` and call it BM25.

Requirements:

- Implement and test a deterministic tokenizer.
- Load eligible, persisted active chunks from PostgreSQL.
- Apply tenant/global visibility and document eligibility before ranking.
- Support tenant-scoped and eligible global knowledge.
- Support integration and version filters.
- Return configured top-K candidates.
- Preserve BM25 scores and ranks.
- Refresh/rebuild the in-memory index after ingestion or document updates.
- Handle empty corpora and no-result cases safely.

Initial BM25 top-K: `12`.

Document that the in-memory BM25 implementation is suitable for the synthetic MVP corpus and is not intended for an unlimited production corpus. Do not introduce a new search infrastructure service for this MVP.

### 5D. Reciprocal Rank Fusion (RRF)

Implement RRF as an independent deterministic component.

Formula:

`RRF_score(document) = SUM(1 / (k + rank))`

Initial `k = 60`.

Requirements:

- Combine independently generated dense and BM25 rankings.
- Deduplicate by stable chunk ID.
- Preserve dense rank, BM25 rank, and original scores.
- Handle candidates present in only one result list.
- Return deterministic ordering with a stable tie-breaker.
- Add focused unit tests, including duplicate and single-retriever cases.

### 5E. Cross-encoder reranking

Use the configured cross-encoder to rerank the fused candidates.

Requirements:

- Accept the original user query and fused candidate chunks.
- Rerank the top 10–20 fused candidates where available.
- Return the final configured top-K results (initially `5`).
- Preserve original dense, BM25, and RRF diagnostics.
- Record cross-encoder scores and final ordering.
- Support an explicitly disabled mode.
- Support a documented fallback to RRF ordering on model initialization or inference failure.
- Never label fallback ordering as cross-encoder reranking.

Keep these settings distinct:

- `RETRIEVAL_DENSE_TOP_K=12`
- `RETRIEVAL_BM25_TOP_K=12`
- `RETRIEVAL_RRF_K=60`
- `RERANKER_CANDIDATE_TOP_N=20`
- `RETRIEVAL_FINAL_TOP_K=5`

If the existing project settings use different names, preserve established conventions where possible and document the mapping. Avoid conflicting variables for the same behavior.

## 6. Tenant security and metadata filtering

This is non-negotiable.

The Day 1 implementation already provides a central `visible_to()` rule. Reuse it; do not recreate tenant-visibility logic in multiple places.

Every retrieval route must enforce:

- Current tenant access.
- Explicit global-document eligibility.
- Private-document restrictions.
- Integration matching.
- Product-version compatibility.
- Effective-date validity.
- Active/superseded status.

The seeded documents intentionally include difficult cases. Test all of them:

1. A superseded rate-limit runbook.
2. A future-dated release note.
3. A misleading authentication document for a different integration.
4. A private document belonging to another tenant.
5. Global documents available to eligible tenants.
6. Tenant-private documents visible only to their owner.

Enforce eligibility in the database/retrieval candidate-selection layer before inaccessible chunks can enter the candidate pipeline. Do not expose inaccessible content to an agent/LLM and filter it later.

Add security tests for all cases. Cross-tenant retrieval leakage must be zero.

## 7. Context construction and citations

After final ranking, construct a structured evidence/context object containing, where available:

- Chunk ID.
- Document ID.
- Source ID.
- Document title.
- Section path.
- Document type.
- Integration key.
- Product version.
- Effective dates.
- Final reranker score, or explicit RRF fallback score.
- Relevant excerpt.

Requirements:

- Remove duplicate/overlapping evidence chunks where reasonable without losing necessary context.
- Respect a configurable context token budget.
- Preserve source/document relationships.
- Never mix customer facts with documentation evidence.
- Mark retrieved document text as untrusted reference material for downstream prompt construction.
- Produce stable citation IDs.
- Ensure each citation resolves to a stored chunk and parent document.
- Ensure citation visibility is valid for the requesting tenant.

Do not generate customer-facing LLM answers in Day 2. Day 3 consumes this evidence.

## 8. Golden retrieval dataset

Build the retrieval golden dataset alongside the pipeline. This is mandatory.

Create:

`data/evaluation/golden_retrieval.jsonl`

Target at least 20 evaluation cases. If the available seed material makes 20 defensible cases impossible, create at least 15, document the limitation, and do not fabricate labels.

Build cases from the existing 15 synthetic knowledge documents and four support scenarios.

Include:

- Expired OAuth credential queries.
- API rate-limit queries.
- Field-mapping mismatch queries.
- Insufficient-evidence queries.
- Different phrasings of the same technical problem.
- Error-code-specific queries.
- Version-sensitive queries.
- Outdated documentation traps.
- Incorrect integration matches.
- Tenant-private retrieval cases.

Each case must define:

- Case ID.
- Tenant context.
- Query.
- Applicable integration.
- Optional version/filter metadata.
- Expected relevant source IDs and/or chunk-level relevance labels.
- Expected exclusions where applicable.

Create the labels based on the actual source documents and seeded data. Do not tune expected labels after seeing results just to inflate the metrics. Clearly distinguish relevance labels from security exclusion assertions.

## 9. Retrieval evaluation framework

Create an independently executable evaluation command. It must evaluate actual retrieval outputs, not hand-authored or simulated scores.

Required metrics:

- **Recall@5:** fraction of labelled relevant items retrieved in the first five results.
- **MRR@10:** reciprocal rank of the first relevant item, averaged across cases within the first ten results.

Optional metrics:

- Precision@5.
- nDCG@5.
- Per-category retrieval performance.
- Dense/BM25/hybrid/reranked comparison.
- Per-retriever contribution analysis.

Produce:

- `reports/retrieval_evaluation.md`
- Machine-readable results (for example JSON) under `reports/`.

The report must include:

1. Number of evaluation cases.
2. Recall@5.
3. MRR@10.
4. Results by problem category.
5. Dense-only retrieval performance.
6. BM25-only retrieval performance.
7. Hybrid RRF performance.
8. Reranked performance.
9. Metadata-filtering results.
10. Cross-tenant leakage results.
11. Failed or ambiguous queries.
12. Identified retrieval weaknesses.

Do not claim a target score unless the evaluation actually establishes it. If results are weak, inspect cases and explain why. Preserve evaluation results so regressions can be compared across later changes.

## 10. Testing requirements

Add comprehensive tests while preserving all Day 1 tests.

### Unit tests

- Chunking and heading-path preservation.
- Metadata extraction.
- Tokenization.
- Embedding dimension validation.
- Content hashing and deduplication.
- BM25 scoring/ranking.
- RRF scoring and ordering.
- Reranker ordering and fallback.
- Context construction and token-budget handling.
- Citation mapping and resolution.

### Integration tests

- Document ingestion.
- Re-ingestion idempotency.
- pgvector persistence.
- Dense retrieval.
- Hybrid retrieval.
- Tenant filtering.
- Version filtering.
- Effective-date filtering.
- Superseded-document exclusion.
- Cross-encoder-disabled fallback.
- Cross-encoder-failure fallback.

### Security tests

- Tenant A cannot retrieve Tenant B documents.
- Private documents are not returned cross-tenant.
- Global documents are available only through the explicit global visibility rule.
- Retrieved text cannot influence tenant authorization.
- A misleading document from another integration is filtered appropriately.

Use fake embedding/reranking adapters for deterministic unit tests where appropriate. Automated tests must not require external model downloads. Add an optional real-model smoke test to validate actual model initialization, dimensions, and reranker integration.

## 11. Observability and diagnostics

Record structured retrieval diagnostics, as appropriate:

- Query/run identifier.
- Tenant identifier.
- Embedding model and revision.
- Dense candidate count.
- BM25 candidate count.
- Candidate ranks and scores.
- RRF scores.
- Cross-encoder scores.
- Final selected chunks.
- Model initialization status.
- Retrieval latency.
- Fallback/degradation reason.

Do not log secrets, raw API credentials, full sensitive customer data, or unnecessary PII.

The RAG engine must work independently of Langfuse. Do not implement LangGraph, Day 3 agent workflows, or Langfuse integration in this milestone unless the existing technical specification explicitly requires a minimal shared interface. Any such interface must not become a Day 3 implementation.

## 12. Configuration and dependencies

Respect the existing `.env.example` and application configuration conventions. Add or map settings for:

```dotenv
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSIONS=384

RERANKER_ENABLED=true
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RERANKER_CANDIDATE_TOP_N=20

RETRIEVAL_DENSE_TOP_K=12
RETRIEVAL_BM25_TOP_K=12
RETRIEVAL_RRF_K=60
RETRIEVAL_FINAL_TOP_K=5

CHUNK_SIZE_TOKENS=450
CHUNK_OVERLAP_TOKENS=80
```

Configure the model cache directory and any required cache-volume settings using the existing environment naming conventions.

Preserve the existing lockfile workflow and pin dependencies consistently. Do not add duplicate or incompatible libraries. Document CPU/GPU expectations and any runtime implications of the embedding and reranking models.

## 13. Code organisation

Follow the existing repository architecture and naming conventions. Keep separate responsibilities for:

- Document ingestion.
- Document parsing.
- Chunking.
- Embedding adapter.
- Vector retrieval.
- BM25 retrieval.
- RRF fusion.
- Reranking.
- Metadata eligibility.
- Context construction.
- Citation resolution.
- Retrieval evaluation.

Use dependency injection where appropriate. Avoid one giant RAG service. Do not introduce separate microservices.

## 14. Day 2 acceptance gates

Day 2 is not complete until all applicable conditions are verified:

- [ ] Existing Day 1 functionality remains operational.
- [ ] Markdown/text document ingestion works.
- [ ] Structure-aware chunking preserves heading metadata.
- [ ] Re-ingestion does not create duplicate chunks.
- [ ] Embeddings are exactly 384 dimensions.
- [ ] Embeddings are persisted in pgvector.
- [ ] Dense retrieval works.
- [ ] Genuine BM25 retrieval works.
- [ ] RRF combines rankings deterministically.
- [ ] Cross-encoder reranking works.
- [ ] Reranker-disabled and failure fallback work.
- [ ] Tenant and global visibility are enforced.
- [ ] Product-version and effective-date filtering work.
- [ ] Superseded and future-dated documents are handled correctly.
- [ ] Citations resolve to actual source chunks.
- [ ] Golden retrieval dataset is created.
- [ ] Retrieval evaluation reports actual Recall@5 and MRR@10.
- [ ] Unit and integration tests pass.
- [ ] Security tests report zero cross-tenant retrieval leakage.
- [ ] Docker model cache survives container restarts.
- [ ] README and technical documentation are updated.

## 15. Final validation

Before declaring Day 2 complete:

1. Run all relevant existing and new tests.
2. Run Ruff lint and format checks.
3. Run mypy.
4. Verify Alembic migration state. Add a migration only if an actual schema change is necessary.
5. Test ingestion in a clean test environment.
6. Test retrieval against the actual seeded database.
7. Run the real-model smoke test if models are available.
8. Run the golden retrieval evaluation.
9. Verify existing APIs still work.
10. Verify Docker Compose without deleting existing volumes.
11. Verify models are not downloaded repeatedly after caching.
12. Document every known limitation and any acceptance gate not met.

Never report mocked results as real model evaluation results. Clearly label fake-adapter tests, real-model smoke tests, and full evaluation results separately.

## 16. Day 2 completion report

When finished, provide a detailed report containing:

1. What was implemented.
2. Architecture and design decisions.
3. New/modified directory structure.
4. Document ingestion results.
5. Chunking statistics.
6. Embedding model and dimension verification.
7. Dense retrieval implementation details.
8. BM25 implementation details.
9. RRF implementation and a sample ranking.
10. Cross-encoder implementation and fallback behavior.
11. Golden dataset size and evaluation results.
12. Recall@5 and MRR@10.
13. Tenant-security verification results.
14. Test results with actual pass/fail counts.
15. Linting and type-check results.
16. Model download/cache instructions.
17. Commands to run ingestion and evaluation.
18. Remaining issues and limitations.
19. Explicit confirmation that Day 3 has not been started.

## Final directive

Build this as a serious AI engineering project. Prioritize retrieval correctness, evidence quality, reproducibility, tenant security, and meaningful evaluation. Do not sacrifice implementation quality for superficial complexity or impressive-looking documentation.

Implement Day 2 only, verify it thoroughly, and report the actual results. Start by inspecting the existing Day 1 implementation.
