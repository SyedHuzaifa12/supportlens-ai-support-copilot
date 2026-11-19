# SupportLens — Implementation Plan & Claude Code Build Guide

**Product:** Evidence-Grounded Multi-Agent Customer Support Resolution Copilot  
**Document:** Implementation Plan  
**Version:** 1.0  
**Target:** Focused 5-day portfolio MVP  

---

## 1. Execution strategy

Build SupportLens as a modular monolith, not a collection of microservices. The five-day target is deliberately narrow: demonstrate one customer-support problem end to end using synthetic data, advanced RAG, a bounded multi-agent workflow, human review and measurable evaluation.

**Build order:**

1. Working backend and seed data.
2. Reliable RAG pipeline and retrieval evaluation.
3. LangGraph orchestration with structured customer context.
4. Verification, human approval, audit and observability.
5. Minimal UI, Docker deployment, tests, documentation and demo.

Do not start with UI polish. Do not add external vendor integrations. Do not create features outside the P0 scope until the complete primary flow works.

## 2. Source-of-truth documents

Claude Code must read and follow these files before implementation:

1. `docs/01_PRD.md` — product requirements and scope.
2. `docs/02_SYSTEM_ARCHITECTURE.md` — components, graph, trust boundaries and data flow.
3. `docs/03_TECHNICAL_SPECIFICATION.md` — schemas, APIs, RAG, tools, tests and configuration.
4. `docs/04_IMPLEMENTATION_PLAN.md` — delivery sequence and acceptance criteria.

If a detail is genuinely unspecified, choose the smallest reasonable implementation that preserves the architecture and document the decision in README or an ADR. Do not silently expand scope.

## 3. Five-day delivery plan

The schedule assumes focused development blocks and AI coding assistance. It is an aggressive MVP estimate, not a promise of commercial production hardening. If a day slips, defer P1 features; do not skip tenant isolation, approval safety or core tests.

### Day 1 — Foundation, database and synthetic domain data

**Goal:** A clean local backend with persistent, realistic customer-support data.

Tasks:
1. Inspect the repository and existing environment before creating files.
2. Create the minimal Python project structure from the architecture document.
3. Add configuration management and `.env.example`.
4. Create Docker Compose with PostgreSQL + pgvector, FastAPI and Streamlit service placeholders.
5. Add SQLAlchemy models and Alembic migrations for tenants, demo users, customers, integrations, sync events, application logs, release events, tickets, knowledge documents, document chunks, analysis runs, proposed actions and audit events.
6. Add a repeatable seed script with at least two tenants so tenant isolation can be tested.
7. Seed one customer and the four required ticket scenarios: expired credential, rate limit, field mapping mismatch and insufficient evidence.
8. Seed synthetic logs/events and at least 8–12 short knowledge documents covering connector setup, auth expiry, rate limits, field mapping, support policy, known issues and release notes.
9. Add health/readiness endpoints and repository/service layers.
10. Add tests for migrations, seeds, tenant-scoped repository methods and health endpoints.

**Day 1 acceptance gate:**
- `docker compose up` starts the DB and API.
- Migrations run from a clean database.
- Seed command is idempotent.
- Ticket list/detail endpoints work.
- Cross-tenant ticket/customer lookup tests deny access.

**Do not do today:** LLM agents, elaborate UI, real integrations or user authentication provider.

### Day 2 — Production-minded RAG pipeline

**Goal:** Ingest knowledge documents and return relevant, correctly filtered, cited evidence.

Tasks:
1. Implement document parsers for Markdown and text. Add PDF only if the core path is complete.
2. Implement section-aware chunking with configurable size/overlap.
3. Add SHA-256 deduplication and metadata extraction.
4. Implement the embedding adapter and dimension validation.
5. Persist document chunks and embeddings in pgvector.
6. Implement tenant/global visibility and integration/version/effective-date filters.
7. Implement dense vector retrieval.
8. Implement BM25 retrieval using `rank_bm25` over persisted active chunks.
9. Implement RRF with configurable `k` and per-retriever diagnostics.
10. Implement cross-encoder reranking with a configurable disable/fallback path.
11. Implement final context construction and stable citation references.
12. Create a retrieval golden set with known relevant source IDs and run Recall@5/MRR@10.
13. Add unit/integration tests for metadata filters, cross-tenant isolation, RRF ranking and reranker fallback.

**Day 2 acceptance gate:**
- Seed documents ingest and re-ingest without duplicates.
- Hybrid retrieval returns relevant chunks with source IDs.
- RRF combines dense and BM25 rankings deterministically.
- Reranker can be enabled or disabled without breaking retrieval.
- Tenant-private documents cannot be retrieved by another tenant.
- Evaluation command reports measured retrieval metrics.

**Do not do today:** Multi-agent orchestration or UI polish.

### Day 3 — LangGraph multi-agent workflow

**Goal:** One ticket can be analysed using structured customer evidence plus RAG evidence.

Tasks:
1. Implement the LLM provider factory and mock/fake provider for tests.
2. Define Pydantic contracts for classification, evidence references, diagnosis, resolution draft and proposed actions.
3. Define typed LangGraph state with immutable server-injected tenant context.
4. Implement classification/query-planning node.
5. Implement deterministic customer-context tools and typed output schemas.
6. Implement knowledge retrieval node using the Day 2 service.
7. Implement diagnosis agent that combines structured and retrieved evidence.
8. Implement resolution agent that drafts supported next steps and a customer reply.
9. Implement bounded retries for provider timeouts/invalid output.
10. Implement safe paths for missing context, no retrieval results and insufficient evidence.
11. Persist analysis run status/input/output.
12. Add workflow tests using fake LLM responses for all four seeded scenarios.

**Day 3 acceptance gate:**
- Expired-credential ticket produces a diagnosis consistent with synthetic `invalid_grant` evidence and the relevant runbook.
- Rate-limit ticket identifies rate-limit evidence and a bounded-backoff recommendation.
- Mapping ticket identifies mapping evidence and relevant documentation.
- Insufficient-evidence fixture abstains or escalates.
- No diagnosis can cite an evidence ID that was not provided to that run.

**Do not do today:** real customer email sending or any external remediation.

### Day 4 — Verification, human approval, audit and quality evaluation

**Goal:** Make the system safe, reviewable and measurable.

Tasks:
1. Implement deterministic citation/evidence verification.
2. Implement tenant visibility verification for citations.
3. Implement PII/secret-pattern masking for prompt and log boundaries.
4. Implement action-specific schemas and hard-coded action allowlist.
5. Implement `schedule_sync_retry` simulator with a rule that rejects retry when authentication is still expired.
6. Implement `create_escalation` simulator if time allows.
7. Implement approval/rejection endpoint with server-side role, tenant, run-state and action checks.
8. Add idempotency key handling and append-only audit events.
9. Implement structured logs with request/run/node IDs and durations.
10. Add optional Langfuse integration behind `LANGFUSE_ENABLED`.
11. Build an evaluation set with at least 12–15 cases; target 20+ if feasible.
12. Measure retrieval, diagnosis/category correctness, citations, abstention and action selection.
13. Add security tests for tenant leakage, unapproved actions, rejected actions, repeated approvals and prompt injection attempts.

**Day 4 acceptance gate:**
- No proposed action executes without valid server-side approval.
- No action executes if it is not allowlisted or its parameters fail validation.
- Repeated approval with the same idempotency key does not duplicate the action.
- An expired OAuth credential cannot be “fixed” by a sync retry.
- All final citations resolve to evidence allowed for the current tenant.
- Evaluation report records actual metrics and dataset size.

**Do not do today:** build a complex admin platform or elaborate monitoring dashboards.

### Day 5 — Minimal UI, integration, deployment and portfolio quality

**Goal:** A reviewer can run the project and understand its engineering value without developer intervention.

Tasks:
1. Build Streamlit ticket inbox.
2. Build ticket detail and analyse action.
3. Build investigation result view with separate customer evidence and knowledge citations.
4. Display diagnosis hypotheses, confidence, limitations, recommended steps and draft customer response.
5. Display approve/reject controls only for pending allowlisted actions.
6. Display action outcome and audit trail.
7. Add a small retrieval diagnostics panel (dense rank, BM25 rank, RRF and reranker score) useful for technical demonstration.
8. Finalise Docker Compose, migration/seed commands and health checks.
9. Run automated tests from a clean environment.
10. Run the evaluation suite and save a generated report under `reports/`.
11. Write README with setup, architecture, demo flow, environment variables, evaluation methodology, actual results, limitations and screenshots.
12. Record a short demo video or GIF if time permits.
13. Update the docs if implementation decisions changed.

**Day 5 acceptance gate:**
- Clean-start setup works from README.
- All P0 acceptance criteria pass.
- Four seeded scenarios are reproducible.
- Automated tests pass.
- Evaluation report is included and does not exaggerate results.
- No real secrets or personal data are committed.

## 4. MVP feature priority

### P0 — Required
- Tenant-scoped synthetic support data.
- Markdown/text knowledge ingestion.
- Dense retrieval + BM25 + RRF + cross-encoder reranking or documented fallback.
- LangGraph typed workflow.
- Structured customer-context tools.
- Diagnosis and resolution with evidence IDs.
- Deterministic verification and abstention.
- Human approval and allowlisted simulated action.
- Audit logs and structured application logs.
- Golden evaluation suite.
- Minimal Streamlit UI and Docker deployment.

### P1 — Only after P0
- PDF ingestion.
- Langfuse hosted tracing.
- OpenTelemetry collector/exporter.
- Redis cache.
- More than one live LLM provider.
- Background task queue or streaming progress.
- Expanded analytics dashboard.

### Never add to MVP without explicit decision
- Real CRM/OAuth credentials.
- Real outbound email/chat.
- Real production remediation.
- Full ticketing or CRM replacement.
- Kubernetes or microservice decomposition.

## 5. Recommended build workflow with Claude Code

Do not ask Claude Code to build the entire platform in one giant prompt. Work through one milestone at a time and require tests before moving on.

### Initial instruction to Claude Code

```text
Read all four files in docs/ before changing code:
- 01_PRD.md
- 02_SYSTEM_ARCHITECTURE.md
- 03_TECHNICAL_SPECIFICATION.md
- 04_IMPLEMENTATION_PLAN.md

Treat them as the source of truth. First inspect the repository and report:
1. Existing files and technology choices.
2. Any conflicts with the specification.
3. A minimal implementation sequence for Day 1.

Do not implement the whole project in one pass. Do not expand scope. Use synthetic data only. Preserve tenant isolation, evidence-grounded output and human approval requirements. Do not invent evaluation results. After each milestone, run relevant tests and report changed files, commands, test results and known gaps.
```

### Day 1 prompt

```text
Implement Day 1 only from docs/04_IMPLEMENTATION_PLAN.md.
Create the minimal project scaffold, config, Docker Compose, SQLAlchemy models, Alembic migrations, tenant-scoped repositories, seed data and health/readiness endpoints. Include the four seeded support scenarios and at least two tenants. Add tests for migrations/seeding and cross-tenant repository access. Do not implement RAG or agents yet. Run tests and report exact results.
```

### Day 2 prompt

```text
Implement Day 2 only. Build the document ingestion and advanced RAG pipeline specified in docs/03_TECHNICAL_SPECIFICATION.md: metadata-aware chunking, embeddings, pgvector dense retrieval, BM25 lexical retrieval, RRF, configurable cross-encoder reranking, tenant/version filters and citations. Add retrieval golden cases and tests. Do not implement the agent workflow or UI yet. Report measured retrieval metrics and all fallbacks honestly.
```

### Day 3 prompt

```text
Implement Day 3 only. Add the LLM provider factory and deterministic fake provider, typed Pydantic schemas, LangGraph state and nodes, customer-context tools, RAG node, diagnosis agent, resolution agent and safe insufficient-evidence path. Persist analysis runs. Test all four seeded scenarios using fake model outputs and run the tests. Do not add external integrations or action execution yet.
```

### Day 4 prompt

```text
Implement Day 4 only. Add deterministic evidence/citation verification, tenant visibility checks, secret/PII masking, allowlisted simulated actions, server-side approval/rejection, idempotency, audit events, structured logs and optional Langfuse tracing. Add security tests for tenant leakage, prompt injection, approval bypass and duplicate actions. Ensure expired credentials cannot be fixed by scheduling a sync retry. Run tests and report exact results.
```

### Day 5 prompt

```text
Implement Day 5 only. Build the minimal Streamlit ticket inbox and investigation/review screens, connect them to FastAPI, display source evidence and retrieval diagnostics, add approve/reject and audit views, finalise Docker Compose and README, run the full test suite and evaluation command. Do not add P1 features unless every P0 acceptance gate passes. Save actual evaluation output and list known limitations.
```

## 6. Claude Code working rules

1. Inspect before editing. Do not overwrite existing useful code without explanation.
2. Implement in small vertical slices and keep the app runnable after each milestone.
3. Run targeted tests after each feature and the full suite at milestone boundaries.
4. Use dependency injection for repositories, model clients and retrieval services where useful.
5. Never place database queries, prompts or business policy in Streamlit UI code.
6. Never trust LLM-generated tenant IDs, roles, approval flags or arbitrary action names.
7. Never let an LLM execute arbitrary SQL, shell commands or arbitrary HTTP requests.
8. Keep all demo data synthetic.
9. Never hard-code API keys or commit `.env`.
10. Never claim a target metric as an achieved result. Run the evaluation and report observed numbers.
11. If a dependency or model is unavailable, use a documented, testable fallback rather than silently changing the architecture.
12. Do not add Redis, a queue, microservices or real SaaS integrations unless P0 is complete and the benefit is justified.
13. Keep README commands consistent with actual scripts and Compose services.
14. At each milestone, report: summary, files changed, commands run, tests passed/failed, measured output and remaining work.

## 7. Seed dataset creation specification

Create a fictional SaaS company and synthetic customers across at least two tenants. Example naming:
- Tenant A: `tenant_northstar`
- Tenant B: `tenant_orbit`
- Integration key: `crm_sync`
- Display label: `CRM Contact Sync`

Required fixtures:

**Fixture A — Expired credential**
- Connector status: `auth_expired`.
- Recent sync error: `invalid_grant`.
- Last successful sync before the credential failure.
- Relevant runbook: reauthorise connector; do not retry until auth is restored.
- Expected diagnosis: expired/invalid OAuth credential.
- Expected action: no sync retry before reauthorisation; suggest support escalation or customer reauthorisation.

**Fixture B — Rate limit**
- Connector status: `rate_limited` or degraded.
- Recent events contain HTTP 429 and retry-after evidence.
- Relevant documentation: bounded exponential backoff and rate-limit policy.
- Expected diagnosis: API rate limit.
- Expected recommendation: wait for cooldown and use bounded retry.
- Optional action: approved simulated sync retry after cooldown.

**Fixture C — Field mapping mismatch**
- Connector status: error.
- Log includes a synthetic field validation error such as unsupported property type.
- Relevant mapping guide describes valid field types.
- Expected diagnosis: field mapping/schema mismatch.
- Expected recommendation: correct mapping or escalate with field details.

**Fixture D — Insufficient evidence**
- Vague ticket message and missing logs/connector state.
- No sufficiently relevant knowledge result.
- Expected outcome: `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`; ask for missing event ID/time range or escalate.

Add a small amount of distractor data and Tenant B documents so retrieval and isolation tests are meaningful. Do not create hundreds of records.

## 8. Final quality checklist

### Product
- [ ] One clear customer problem is solved end to end.
- [ ] No full helpdesk scope creep.
- [ ] Four seeded scenarios are reproducible.
- [ ] UI separates evidence from AI-generated conclusions.

### RAG
- [ ] Ingestion preserves source and version metadata.
- [ ] Dense and BM25 retrieval run independently.
- [ ] RRF implementation is unit tested.
- [ ] Cross-encoder reranking is measured or fallback is explicit.
- [ ] Tenant/version filters are applied before LLM context construction.
- [ ] Citation IDs resolve to persisted chunks.
- [ ] Retrieval evaluation reports dataset size and observed values.

### Agents and production AI
- [ ] LangGraph state is typed and tenant context is immutable.
- [ ] Agent outputs use Pydantic schemas.
- [ ] Customer facts come from tools, not LLM invention.
- [ ] Diagnosis separates facts, inferences and hypotheses.
- [ ] Insufficient evidence causes abstention/escalation.
- [ ] Retries are bounded and failures are traceable.

### Safety and backend
- [ ] Tenant isolation tests pass.
- [ ] Approval is enforced server-side.
- [ ] Only allowlisted actions are executable.
- [ ] Actions are idempotent and audited.
- [ ] Expired OAuth credentials cannot be bypassed with a sync retry.
- [ ] Secrets and real customer data are not committed.

### Delivery
- [ ] Clean Docker Compose startup works.
- [ ] Migrations and seed commands are documented.
- [ ] Full test suite passes.
- [ ] Evaluation report is saved.
- [ ] README includes limitations and architecture.
- [ ] Demo walkthrough is reproducible.

## 9. Resume and portfolio reporting guidance

Only after implementation and evaluation, write project bullets using measured facts. Potential bullet structure:

- Built a LangGraph-based multi-agent support-resolution copilot combining tenant-scoped customer diagnostics with hybrid RAG (BM25, dense retrieval, RRF and cross-encoder reranking) to generate evidence-cited diagnoses and human-reviewed resolution recommendations.
- Implemented typed agent workflows, structured tool calling, grounding verification, tenant isolation, approval-gated simulated actions, idempotency and audit logging.
- Evaluated retrieval and diagnosis using a documented synthetic golden dataset; report the actual Recall@5, MRR, diagnosis accuracy, abstention and safety-test results.

Do not claim production customer adoption, real ticket deflection, reduced support time or a specific accuracy percentage unless you have measured and can substantiate it.
