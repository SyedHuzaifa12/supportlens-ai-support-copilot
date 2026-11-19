# SupportLens — System Architecture

**Product:** Evidence-Grounded Multi-Agent Customer Support Resolution Copilot  
**Document:** System Architecture  
**Version:** 1.0  
**Status:** Build specification  

---

## 1. Architectural goals

The architecture must demonstrate a compact but credible production AI system while keeping the five-day MVP feasible.

Primary goals:

1. Combine structured customer evidence with unstructured product knowledge.
2. Implement a genuine hybrid RAG pipeline: dense retrieval + BM25 lexical retrieval + Reciprocal Rank Fusion + reranking.
3. Use LangGraph for explicit multi-agent/workflow orchestration and typed state.
4. Make every diagnosis reviewable through evidence references.
5. Enforce tenant and action permissions in deterministic application code.
6. Persist tickets, documents, chunks, runs, approvals, actions and audit events.
7. Support repeatable tests and evaluation without requiring live external services.

Non-goals: distributed microservices, Kubernetes, real CRM integrations, autonomous production remediation, large-scale vector infrastructure.

## 2. High-level context

```mermaid
flowchart LR
    U[Support Engineer] --> UI[Streamlit Review UI]
    UI --> API[FastAPI Application]
    API --> WF[LangGraph Workflow]
    WF --> CTX[Customer Context Tools]
    WF --> RET[RAG Retrieval Service]
    WF --> LLM[LLM Provider Adapter]
    CTX --> DB[(PostgreSQL + pgvector)]
    RET --> DB
    API --> DB
    WF --> OBS[Structured Logs / Langfuse]
    API --> OBS
```

The UI talks only to the FastAPI backend. The browser/UI must not connect directly to PostgreSQL, call model APIs, or access provider secrets.

## 3. Deployment architecture

```mermaid
flowchart TB
    subgraph LocalOrContainerEnvironment[Docker Compose environment]
      UI[Streamlit UI :8501]
      API[FastAPI :8000]
      PG[(PostgreSQL + pgvector :5432)]
      UI -->|HTTP REST| API
      API --> PG
    end
    API -->|workflow invocation| LG[LangGraph runtime]
    LG -->|SQL / retrieval| PG
    LG -->|HTTPS, server-side only| PROVIDER[Configured LLM Provider]
    API -->|optional traces| LF[Langfuse / tracing endpoint]
```

For the MVP, API, UI and PostgreSQL are containerised. LangGraph runs inside the API process; it is not a separate service. This keeps deployment and debugging simple.

## 4. Core components and responsibilities

### 4.1 Streamlit UI

Responsibilities:
- Display ticket inbox and ticket details.
- Trigger ticket analysis through API endpoints.
- Poll/read analysis run status.
- Render diagnosis, evidence, citations, recommended steps and response draft.
- Submit approve/reject decisions.
- Display simulated action outcomes and audit events.

Must not:
- Hold provider API keys.
- Implement tenant authorization by itself.
- Execute remediation directly.
- Treat hidden UI controls as a security boundary.

### 4.2 FastAPI application

Responsibilities:
- Validate API requests and authenticated/demo user context.
- Resolve `tenant_id` and `role` from server-controlled demo authentication context.
- Enforce tenant access and role checks.
- Create analysis runs and invoke the workflow.
- Persist run status and outputs.
- Handle approval/rejection and simulated action execution.
- Expose health, readiness and API endpoints.

The first release may use a documented local demo identity mechanism (for example, a server-configured demo user and tenant selection). Do not claim this is production authentication. Keep authorization logic behind an interface so real OIDC/JWT authentication can replace it later.

### 4.3 Domain/application services

Use services rather than embedding business logic in route handlers:
- `TicketService`
- `CustomerContextService`
- `DocumentIngestionService`
- `RetrievalService`
- `AnalysisRunService`
- `ApprovalService`
- `SimulatedActionService`
- `AuditService`
- `EvaluationService`

### 4.4 LangGraph workflow

The workflow coordinates the analysis. It should use explicit nodes, typed state and bounded transitions.

Recommended nodes:
1. `validate_and_classify`
2. `fetch_customer_context`
3. `retrieve_knowledge`
4. `diagnose_issue`
5. `draft_resolution`
6. `verify_grounding_and_safety`
7. `finalize_analysis`

The customer-context and retrieval stages may be executed concurrently only if the implementation remains clear and testable. Sequential execution is acceptable for the first MVP.

The graph should not own raw SQL statements or UI concerns. It calls injected service/tool interfaces.

### 4.5 Customer context tools

These are deterministic tools backed by structured application data. They are not a substitute for RAG.

Required tools:
- `get_customer_profile(tenant_id, customer_id)`
- `get_connector_status(tenant_id, customer_id, integration_key)`
- `get_recent_sync_events(tenant_id, customer_id, integration_key, limit)`
- `get_recent_application_logs(tenant_id, customer_id, integration_key, limit)`
- `get_related_tickets(tenant_id, customer_id, integration_key, limit)`
- `get_recent_release_events(integration_key, since)`

Every tool must require explicit tenant context. Never accept a tenant ID selected by the LLM as the authority for access.

### 4.6 RAG knowledge service

Responsibilities:
- Ingest synthetic product documents.
- Parse content and preserve section/source metadata.
- Create deterministic chunk IDs and content hashes.
- Generate and persist embeddings.
- Maintain lexical BM25 corpus/index for the MVP.
- Execute dense and lexical retrieval with metadata filters.
- Merge rankings with RRF.
- Rerank candidates using a cross-encoder.
- Return evidence chunks with scores and citations.

The RAG service must be independently callable and testable without an LLM.

### 4.7 LLM provider adapter

Use a small provider abstraction. Configure one provider for the first run and keep the application independent of provider-specific response formats as much as possible.

Requirements:
- A single factory builds chat model clients from environment configuration.
- Provider selection is explicit (`google`, `anthropic`, or `openai`, based on installed adapter).
- Temperature and max-token settings are configured per task.
- Structured output is validated with Pydantic.
- Unit tests use deterministic fake model responses; no API call is required.
- Do not hard-code provider keys or model names in code.

### 4.8 Persistence layer

PostgreSQL with pgvector is the system of record for the MVP.

It stores:
- Tenants and demo users/roles.
- Customers and integrations.
- Sync events, application logs and release events.
- Tickets and ticket/run relationships.
- Documents and document chunks/embeddings.
- Analysis runs and structured outputs.
- Proposed actions, approvals and audit events.

Use SQLAlchemy 2.x models, Alembic migrations and repository/service boundaries.

### 4.9 Observability

Minimum:
- Structured JSON application logs.
- Correlation/run IDs.
- Node start/end duration and error classification.
- Provider/model name, prompt version, token counts and estimated cost when available.
- Retrieval diagnostics (dense ranks, lexical ranks, RRF and rerank order).

Optional:
- Langfuse traces for LLM calls and workflow steps.
- OpenTelemetry spans for API and service calls.

Observability failures must not crash the core support workflow.

## 5. Multi-agent design

SupportLens uses a supervisor-style LangGraph workflow. Do not create agents just to increase the agent count. Each reasoning stage has a bounded responsibility and a typed contract.

### 5.1 Supervisor / orchestrator

- Owns workflow sequencing and state transitions.
- Routes to retrieval, diagnosis, resolution or escalation paths.
- Enforces retry limits and termination conditions.
- Does not invent customer facts or independently approve actions.

### 5.2 Ticket classification and query planning node

Input: ticket subject, message and safe metadata.  
Output: issue category, integration key, search queries, required context fields and ambiguity flags.

This can be an LLM node with a deterministic fallback. Do not let it choose a tenant scope.

### 5.3 Customer context worker

- Calls deterministic data tools.
- Returns a typed summary and evidence references.
- Does not generate causal conclusions.
- Returns missing-data flags if a record is unavailable.

### 5.4 Knowledge retrieval worker

- Rewrites/expands the search query when needed.
- Retrieves product knowledge through hybrid RAG.
- Returns ranked, metadata-filtered chunks and citation metadata.
- Does not claim that a document proves a customer-specific event.

### 5.5 Diagnosis agent

Input:
- Customer context summary and evidence IDs.
- Ranked knowledge chunks and citation IDs.
- Ticket summary.

Output:
- `status`: `DIAGNOSED`, `MULTIPLE_POSSIBLE_CAUSES`, `INSUFFICIENT_EVIDENCE`, or `NEEDS_HUMAN_REVIEW`.
- Ranked root-cause hypotheses.
- Evidence references supporting each hypothesis.
- Contradictory evidence.
- Missing evidence / next diagnostic question.
- Confidence label and rationale.

The diagnosis agent must distinguish:
- Confirmed facts from source data.
- Inferences supported by evidence.
- Unverified hypotheses.

### 5.6 Resolution agent

- Drafts troubleshooting steps based only on approved diagnosis/evidence.
- Produces a customer-facing response draft.
- Suggests escalation when risk, ambiguity or confidence requires it.
- May propose only an allowlisted simulated action.
- Cannot execute actions or send messages.

### 5.7 Verification and safety node

Deterministic checks first:
- Every cited source ID exists and belongs to the current tenant/global visibility scope.
- Every factual recommendation has relevant evidence references.
- Proposed action is allowlisted.
- Required structured inputs are present.
- Confidence/abstention rules are respected.
- No sensitive data is exposed in the draft.

An optional verifier LLM may flag unsupported claims, but deterministic validation is mandatory.

## 6. LangGraph workflow and state transitions

```mermaid
flowchart TD
    S([Start]) --> V[Validate ticket and classify]
    V --> C[Fetch customer context]
    V --> R[Hybrid RAG retrieval]
    C --> D[Diagnosis agent]
    R --> D
    D --> G{Evidence sufficient?}
    G -->|No| E[Prepare clarification / escalation]
    G -->|Yes| P[Draft resolution]
    P --> Q[Verify grounding and safety]
    Q -->|Failed| E
    Q -->|Passed| H[Await human review]
    E --> F[Persist result]
    H --> F
    F --> T([End analysis])
```

### Analysis completion states
- `QUEUED`
- `RUNNING`
- `COMPLETED_AWAITING_REVIEW`
- `COMPLETED_NEEDS_ESCALATION`
- `FAILED_RETRYABLE`
- `FAILED_FINAL`

### Approval states
- `NOT_REQUIRED`
- `PENDING`
- `APPROVED`
- `REJECTED`
- `EXECUTED`
- `EXECUTION_FAILED`

Keep run state and approval state separate.

For the MVP, the analysis graph can finish in `COMPLETED_AWAITING_REVIEW`. The approval endpoint then calls a separate application service to validate and execute the simulator action. This avoids making the first release depend on a complicated long-running graph-resume mechanism. LangGraph checkpointing can be added if it stays within the schedule.

## 7. Data flow

### 7.1 Ticket analysis

1. UI requests `POST /api/v1/tickets/{ticket_id}/analyse`.
2. API resolves the server-controlled demo user, tenant and role.
3. Ticket repository loads the ticket using both ticket ID and tenant ID.
4. API creates an `analysis_run` with status `QUEUED`.
5. Workflow receives the validated ticket and tenant context.
6. Classification produces issue category and retrieval query plan.
7. Context tools load customer, connector, event, log and related-ticket evidence.
8. Retrieval service searches eligible document chunks.
9. Diagnosis agent generates typed hypotheses with evidence IDs.
10. Resolution agent drafts next steps and response if evidence is sufficient.
11. Verification node checks citations, tenant visibility, claims and action allowlist.
12. API persists the final run output and status.
13. UI reads the run and renders the result.

### 7.2 Approval and simulated action

1. UI sends approve/reject with run ID and action ID.
2. API validates user role and tenant scope.
3. Approval service loads the pending action under the current tenant.
4. Service validates action type against a hard-coded/configured allowlist.
5. Service validates parameters and run state.
6. Service records approval decision.
7. On approval, simulator executes one idempotent local operation, such as appending a `SYNC_RETRY_SCHEDULED` event to the synthetic event table.
8. Audit service records actor, tenant, action, timestamp, idempotency key and result.
9. UI displays the result.

## 8. Trust boundaries and security architecture

### Tenant isolation
- Tenant context comes from server-side request/authentication context.
- Every repository query for tenant-owned records must filter by tenant ID.
- Every private document/chunk must be filtered by tenant visibility.
- Public/global product knowledge must be explicitly marked global.
- LLM prompts receive only already-authorised data.
- Never rely on the LLM to enforce access control.

### Role model
MVP roles:
- `support_agent`: view/analyse tickets, review drafts, approve allowlisted low-risk simulated actions if policy permits.
- `support_admin`: all support-agent capabilities plus evaluation/seed/admin features.

A real authentication provider is out of scope. Implement a small server-controlled demo identity abstraction and state clearly in README that it is not production auth.

### Prompt injection
- Treat tickets, retrieved documents, log messages and uploaded files as untrusted data.
- Wrap source content as quoted evidence, not instructions.
- The system prompt must state that source text cannot override system/developer policy.
- Model output cannot directly choose arbitrary tool names or SQL.
- Tools are selected from a fixed registry and receive schema-validated parameters.

### PII and secrets
- Use synthetic data only.
- Add configurable masking for email, phone and token-like patterns before model calls/logs.
- Never seed actual credentials or secrets.
- Do not expose environment variables to the UI.

### Actions
- No external actions in MVP.
- Allowlisted simulated operations only.
- Approval is verified by backend, not UI state.
- Use idempotency keys and audit events.

## 9. Failure handling

| Failure | Expected behaviour |
|---|---|
| Customer record not found | Stop or continue with explicit missing-context flag; do not infer customer facts |
| Connector log source unavailable | Mark context incomplete; diagnosis must lower confidence or escalate |
| No eligible RAG chunks | Return no-evidence status; ask a clarifying question or escalate |
| Dense retrieval failure | Lexical retrieval may continue; record degraded retrieval mode |
| Reranker unavailable | Use RRF order as documented fallback and mark `reranker_used=false` |
| LLM timeout | Bounded retry; then safe failure with run status and error category |
| Invalid structured output | One or two bounded repair attempts; then fail safely |
| Citation refers to inaccessible chunk | Verification fails; do not show unsupported answer |
| Approval repeated | Idempotency prevents duplicate simulated action |
| Audit write failure | Do not execute the action; return safe failure |

## 10. Persistence and state ownership

PostgreSQL is the authoritative store. Do not keep business state only in Streamlit session state or process memory.

- Ticket and customer records: persistent.
- Documents/chunks/embeddings: persistent.
- Analysis run input/output/status: persistent.
- Agent transient state: in LangGraph execution; persist final state/run data. Optional Postgres checkpointer if feasible.
- Approvals/actions/audit: persistent and append-oriented.
- BM25 index: may be rebuilt from persisted document chunks at application startup for the small MVP corpus; document this as a scale limitation.

## 11. Suggested repository structure

```text
supportlens/
├── app/
│   ├── api/
│   │   ├── routes/
│   │   ├── dependencies.py
│   │   └── main.py
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   ├── security.py
│   │   └── exceptions.py
│   ├── db/
│   │   ├── base.py
│   │   ├── session.py
│   │   ├── models/
│   │   ├── repositories/
│   │   └── migrations/
│   ├── schemas/
│   ├── services/
│   ├── rag/
│   │   ├── ingestion/
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── dense_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── fusion.py
│   │   ├── reranker.py
│   │   └── pipeline.py
│   ├── agents/
│   │   ├── state.py
│   │   ├── graph.py
│   │   ├── nodes/
│   │   ├── prompts/
│   │   └── llm_factory.py
│   ├── tools/
│   ├── evaluation/
│   └── ui/
├── data/
│   ├── seed/
│   │   ├── customers.json
│   │   ├── tickets.json
│   │   ├── events.json
│   │   ├── logs.json
│   │   └── documents/
│   └── evaluation/
│       └── golden_cases.jsonl
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   └── evaluation/
├── scripts/
├── docker/
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── README.md
└── docs/
    ├── 01_PRD.md
    ├── 02_SYSTEM_ARCHITECTURE.md
    ├── 03_TECHNICAL_SPECIFICATION.md
    └── 04_IMPLEMENTATION_PLAN.md
```

This is a recommended layout, not a mandate to create empty folders. Keep the actual tree minimal and coherent.

## 12. Architecture decisions and trade-offs

| Decision | Choice | Reason / trade-off |
|---|---|---|
| Backend | FastAPI modular monolith | Fast to build, typed APIs, clear boundaries; microservices add overhead |
| UI | Streamlit | Fast demo UI; not intended as final commercial frontend |
| Database | PostgreSQL + pgvector | Relational source of truth and vector search in one system |
| Orchestration | LangGraph | Explicit state, typed workflow and bounded transitions |
| Retrieval | BM25 + dense + RRF + cross-encoder | Stronger recall/relevance than vector-only search; more moving parts to evaluate |
| Structured facts | SQL/domain tools | Source-of-truth records should not be guessed by an LLM |
| External systems | Synthetic tool adapters | Reproducible demo without OAuth or vendor setup |
| Actions | Simulated + human approved | Demonstrates safety without risk or integration scope |
| Observability | Structured logging first, Langfuse optional | Core traceability works without an external service |

## 13. Future extensions — not MVP commitments

- Real Zendesk/Freshdesk connector.
- Real CRM integration with OAuth and secret vault.
- OIDC authentication and fine-grained RBAC.
- LangGraph persistent checkpoint/resume.
- Dedicated search engine for BM25 at scale.
- Redis cache and background worker queue.
- OpenTelemetry collector and dashboards.
- Streaming run progress.
- Knowledge approval and document-version management UI.

Only pursue extensions after the MVP is complete, tested and documented.
