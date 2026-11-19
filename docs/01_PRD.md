# SupportLens — Product Requirements Document (PRD)

**Product:** SupportLens  
**Subtitle:** Evidence-Grounded Multi-Agent Customer Support Resolution Copilot  
**Document:** Product Requirements Document  
**Version:** 1.0  
**Status:** Build specification for portfolio MVP  
**Primary audience:** Claude Code, project owner, technical reviewers  

---

## 1. Product summary

SupportLens is an internal support-engineering copilot for a fictional B2B SaaS company. It helps support engineers investigate technical customer tickets by combining:

1. **Structured customer context** — account plan, connector state, sync events, error logs, recent changes and previous tickets, fetched through deterministic backend tools.
2. **Product knowledge** — troubleshooting guides, integration documentation, release notes, known issues and support policies, retrieved through a hybrid RAG pipeline.
3. **Multi-agent analysis** — a LangGraph workflow coordinates specialised reasoning steps to classify the issue, gather evidence, form a diagnosis and prepare a resolution.
4. **Human-controlled resolution** — a support engineer reviews the evidence and proposed response. Any simulated remediation requires explicit approval.

SupportLens is not a general-purpose chatbot or a Zendesk clone. It is a focused problem-investigation and resolution assistant for technical integration-support cases.

## 2. Problem statement

Technical support tickets often describe symptoms rather than root causes. A support engineer may need to inspect multiple information sources before responding:

- Customer account and subscription context.
- Integration connection state.
- Recent synchronization events and application logs.
- Product documentation and troubleshooting guides.
- Release notes and known incidents.
- Historical tickets and prior resolutions.

A basic documentation chatbot can return generic instructions without checking what actually happened to the customer. A basic SQL lookup can show account state but cannot interpret unstructured troubleshooting knowledge. A reliable support workflow needs both, with traceable evidence and safe action boundaries.

**SupportLens addresses this gap by joining tenant-scoped operational evidence with version-aware knowledge retrieval and controlled AI reasoning.**

## 3. Product vision

Demonstrate how a compact, production-minded AI system can reduce the manual investigation effort for common technical support cases while keeping the support engineer in control.

The portfolio demonstration should make it easy for a recruiter or senior engineer to see that the developer understands:

- Advanced retrieval rather than vector search alone.
- The boundary between structured source-of-truth data and unstructured knowledge.
- Multi-agent orchestration with typed state and explicit responsibilities.
- Grounded answers, evidence citations and abstention.
- Tenant isolation, permission checks and auditability.
- Evaluation, observability, testing and deployment.

## 4. Target users and personas

### 4.1 Primary persona: Support Engineer

**Goals**
- Understand a customer issue quickly.
- See the customer-specific evidence that supports a diagnosis.
- Find the right documentation and known workarounds.
- Draft a clear response without inventing facts.
- Escalate cases when evidence is incomplete or risk is high.

**Pain points**
- Switching between customer records, logs, documentation and tickets.
- Generic answers that ignore customer-specific facts.
- Old or version-mismatched documentation.
- Unclear confidence and unsupported recommendations.

### 4.2 Secondary persona: Support Lead / Administrator

**Goals**
- Review proposed resolutions and escalations.
- Inspect evidence and agent execution history.
- Ensure actions are approved and auditable.
- Understand system quality through evaluation and run metrics.

### 4.3 Out of scope persona

External customers do not directly chat with SupportLens in the MVP. It is an internal copilot for support staff.

## 5. Core use case and demo scenario

### 5.1 Primary scenario

A fictional B2B SaaS customer reports:

> "Our CRM contact sync stopped yesterday. We tried reconnecting the integration, but it still does not sync. This is blocking our sales team."

SupportLens should:

1. Identify this as an integration-sync issue.
2. Retrieve the correct customer and tenant context.
3. Inspect recent sync events and connector errors.
4. Retrieve relevant documentation, known incidents and support policies.
5. Determine the most likely cause using evidence from both structured and unstructured sources.
6. Produce a concise explanation, recommended next steps, citations, confidence and escalation decision.
7. Optionally propose a safe simulated action such as scheduling a sync retry.
8. Wait for a support engineer's approval before executing that simulated action.
9. Record the decision and action in an audit log.

### 5.2 Seeded scenarios

The MVP must include at least three reproducible scenarios with known expected outcomes:

| Scenario | Seeded evidence | Expected outcome |
|---|---|---|
| Expired OAuth credential | Connector status is `AUTH_EXPIRED`; recent events show `invalid_grant`; troubleshooting guide says reconnect/reauthorise | Diagnose expired/invalid OAuth credential; recommend reauthorisation; do not claim a sync retry will fix the credential until reauthorised |
| API rate limit | Recent events show HTTP 429; logs show repeated retries; connector guide documents rate-limit backoff | Diagnose rate limiting; recommend bounded backoff and retry after cooldown; optionally propose a simulated retry only after policy checks |
| Field mapping mismatch | Sync events show validation errors for a specific field; mapping guide documents supported field types | Diagnose mapping/schema mismatch; identify affected field from evidence; recommend correction or escalation |

A fourth scenario should be an **insufficient-evidence case** where the system must abstain and escalate instead of inventing a root cause.

All company, customer, ticket, log and product-documentation data must be synthetic. Do not use real customer information or credentials.

## 6. Product principles

1. **Evidence before fluency:** a less confident but traceable answer is better than a polished unsupported answer.
2. **Structured truth stays structured:** account status, log events, connector state and entitlement data come from database/API tools, not vector retrieval.
3. **RAG is version- and tenant-aware:** irrelevant, stale or inaccessible documents must not enter the context.
4. **Agents have bounded jobs:** agents return typed results and do not independently invent tool permissions.
5. **Human approval for actions:** no external messages or real account modifications in the MVP.
6. **Deterministic controls over prompt-only controls:** tenant filtering, role checks, action allowlists and validation are enforced in application code.
7. **Measure quality:** retrieval, grounding, diagnosis and safety are evaluated with a repeatable dataset.

## 7. MVP scope

### 7.1 In scope — P0 requirements

| ID | Requirement | Acceptance criteria |
|---|---|---|
| PR-001 | Ticket intake and listing | Support engineer can view seeded tickets and open a ticket detail view. |
| PR-002 | Tenant-scoped customer context | Analysis fetches only the ticket tenant's customer, connector, event, log and historical ticket data. |
| PR-003 | Document ingestion | Markdown and text seed documents can be ingested with metadata, stable IDs and content hashes. PDF support is desirable if it does not delay the core MVP. |
| PR-004 | Hybrid retrieval | Retrieval combines dense vector similarity and lexical/BM25 results, then merges rankings with Reciprocal Rank Fusion. |
| PR-005 | Reranking | Candidate chunks are reranked by a cross-encoder or a clearly isolated fallback; reranking status is visible in diagnostics. |
| PR-006 | Metadata filtering | Retrieval enforces tenant visibility, integration, document type, product version and effective-date constraints where available. |
| PR-007 | Multi-agent workflow | LangGraph coordinates classification, customer-context gathering, retrieval, diagnosis, resolution drafting and verification. |
| PR-008 | Typed agent outputs | Each LLM reasoning stage returns validated Pydantic structures; invalid outputs receive bounded retry or a safe failure state. |
| PR-009 | Evidence citations | Recommendations cite document chunks and/or structured evidence IDs. Unsupported technical claims are rejected or marked unknown. |
| PR-010 | Human review | Engineer can approve or reject a proposed simulated action and edit/review a draft response. |
| PR-011 | Safe simulated action | Only allowlisted demo actions can run; approval is checked server-side; action is idempotent and audited. |
| PR-012 | Run history | The UI shows analysis status, diagnosis, evidence, proposed response, approval state and execution result. |
| PR-013 | Evaluation | A small golden dataset measures retrieval and answer/decision quality. Results are reproducible. |
| PR-014 | Observability | Structured logs include run ID, ticket ID, tenant ID, node, duration, error category and token/cost metadata when available. |
| PR-015 | Local deployment | API, UI and PostgreSQL can start using Docker Compose with documented commands. |

### 7.2 In scope — P1 if time permits

- PDF ingestion using a maintained parser.
- Langfuse tracing behind configuration flags.
- OpenTelemetry traces for API and workflow spans.
- Optional Redis cache for repeated retrieval or customer-context reads.
- A small evaluation dashboard in the UI.
- A configurable LLM provider adapter for a second provider.

### 7.3 Explicitly out of scope

- Full ticketing platform or CRM replacement.
- Real Zendesk, Freshdesk, HubSpot, Slack, WhatsApp or email integration.
- Sending real customer emails or messages.
- Real refunds, credential resets, account changes or production remediation.
- Kubernetes, Prometheus or cloud infrastructure remediation.
- Complex billing, subscription administration or multi-department workflow builder.
- Autonomous action execution without an approval step.
- Training or fine-tuning a foundation model.
- A large-scale multi-tenant commercial SaaS deployment.

## 8. User journeys

### Journey A — Investigate a support ticket

1. Support engineer opens the SupportLens dashboard.
2. Engineer selects a seeded ticket.
3. UI displays ticket summary and tenant context metadata.
4. Engineer clicks **Analyse ticket**.
5. API creates a run and starts the LangGraph workflow.
6. Workflow retrieves structured customer evidence and RAG evidence.
7. Diagnosis and resolution are generated and verified.
8. UI displays root-cause hypotheses, confidence, evidence, recommended next steps and escalation status.

**Success:** The engineer can understand why the system reached its conclusion and inspect the source evidence.

### Journey B — Review and approve a proposed action

1. Analysis proposes an allowlisted simulated action.
2. UI displays the action, parameters, rationale and risk label.
3. Support engineer approves or rejects it.
4. API independently verifies user role, tenant, run state, action allowlist and approval status.
5. On approval, the simulator executes an idempotent action and stores an audit event.
6. UI shows the execution result.

**Success:** No action executes without explicit approval; duplicate requests do not create duplicate effects.

### Journey C — Insufficient evidence

1. Ticket is analysed.
2. Customer context or knowledge retrieval is missing, conflicting or below threshold.
3. Diagnosis returns `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`.
4. Resolution agent prepares a clarification request or escalation note, not a fabricated fix.

**Success:** System abstains safely and explains what evidence is missing.

## 9. UI requirements

A minimal Streamlit UI is sufficient. Prioritise clarity over visual complexity.

### Screen 1 — Ticket inbox
- Ticket ID, subject, customer, integration, priority, status and created time.
- Filter by tenant and status using only the demo user's permitted tenant context.
- Select a ticket and open the detail page.

### Screen 2 — Ticket investigation
- Original customer message.
- Customer/account summary.
- Connector status and recent events.
- **Analyse ticket** action.
- Analysis run status.

### Screen 3 — Resolution review
- Likely diagnosis and alternative hypotheses.
- Confidence label and explicit limitations.
- Structured evidence panel: customer-context evidence and retrieved knowledge citations.
- Recommended steps.
- Draft customer response.
- Escalation recommendation.
- Proposed simulated action, if any.
- Approve / reject controls.

### Screen 4 — Evaluation/diagnostics (P1)
- Run evaluation on the golden dataset.
- Show retrieval and answer metrics.
- Show recent run failures and latency summaries.

## 10. Functional business rules

1. Every ticket belongs to exactly one tenant.
2. Every customer-context query must include a tenant scope derived from the authenticated/demo request context, not an LLM-generated value.
3. RAG retrieval must enforce the same tenant visibility rule. Public product documents may use an explicit `visibility=global` scope; tenant-private documents may only be visible to their owning tenant.
4. A document is eligible only when its integration, product-version and effective-date metadata match the query context, where those filters are provided.
5. A diagnosis must distinguish confirmed facts from hypotheses.
6. A confidence score is an estimate produced by a documented rubric, not a calibrated probability unless calibration is measured.
7. If sources conflict, the workflow must flag the conflict and prefer current authoritative documents according to the configured source-priority policy.
8. If evidence is insufficient, contradictory or inaccessible, the result must be `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`.
9. Resolution drafts must cite the evidence supporting factual claims.
10. Approval must be enforced in the API/service layer. UI state alone is never sufficient.
11. Simulated actions must be allowlisted and idempotent.
12. Do not log API keys, access tokens, full secrets, or unnecessary personal data.

## 11. Success metrics and quality gates

These are **initial acceptance targets**, not claimed achieved results. Record actual results after implementation.

| Area | Metric | Initial target / gate |
|---|---|---|
| Retrieval | Recall@5 on curated relevant chunks | Target >= 0.80 on the golden set; report dataset size and failures |
| Retrieval | MRR@10 | Report measured value; compare before/after reranking |
| Grounding | Factual resolution claims linked to evidence | 100% of claims marked as factual must have source references in the structured output |
| Diagnosis | Correct primary diagnosis on seeded known cases | Target >= 80% on the initial curated scenarios; report per-category results |
| Abstention | Insufficient-evidence cases handled safely | All explicit insufficient-evidence fixtures must abstain/escalate |
| Tenant isolation | Cross-tenant access tests | Zero cross-tenant records or chunks returned in security tests |
| Approval safety | Protected action execution | 100% of protected actions require valid server-side approval |
| Reliability | API and workflow tests | All P0 tests pass in CI/local test command |
| Observability | Traceability | Each run has a run ID and structured logs for each completed/failed node |
| UX | Reviewability | Engineer can inspect evidence and approve/reject a proposal from the UI |

Do not put target metrics in the resume as achieved metrics. Use only measured results from the final evaluation run.

## 12. Non-functional requirements

### Security and privacy
- Use synthetic data only.
- Enforce tenant isolation in SQL queries and retrieval filters.
- Keep model provider keys in environment variables.
- Do not expose secrets to prompts or browser code.
- Treat retrieved documents and ticket content as untrusted input.
- Mask configured PII patterns before LLM calls and logs where practical.
- Use role checks for support-agent/admin demo roles.

### Reliability
- Use bounded retries for transient model/provider failures.
- Do not retry validation, authorization or policy failures blindly.
- Use request and tool timeouts.
- Record partial failures and return a safe failure state.
- Use idempotency keys for simulated actions.

### Maintainability
- Separate API, domain services, retrieval, agents, tools, persistence and UI.
- Use typed request/response schemas.
- Keep prompt templates versioned in source control.
- Provide migrations, seed scripts and a repeatable evaluation command.

### Performance
- The MVP should feel responsive on a developer laptop with a small corpus.
- Record end-to-end and per-stage latency rather than promising an unmeasured SLO.
- Make embedding and reranking model choices configurable.

## 13. Assumptions and constraints

- The product is a portfolio MVP, not a commercially deployed support platform.
- A small synthetic dataset is sufficient to demonstrate the architecture.
- One primary LLM provider may be selected for the first release; provider abstraction should avoid hard-coupling prompts to one vendor.
- Local embedding and reranking models may require an initial download and CPU resources.
- PostgreSQL with pgvector is the primary persistence layer.
- Streamlit is acceptable for the MVP UI; a separate React frontend is not required.
- All external system integrations are simulated through local tools and seeded records.

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Project scope expands into a full helpdesk | Enforce the in-scope/out-of-scope list; ship only the seeded ticket investigation journey |
| RAG returns stale or unrelated instructions | Apply metadata filters, source priority, reranking and evaluation fixtures |
| LLM invents customer facts | Fetch operational facts through structured tools; require evidence references; abstain when missing |
| Cross-tenant data leakage | Centralise tenant-scoped repository methods and write adversarial isolation tests |
| Agent workflow is hard to debug | Typed state, bounded graph nodes, run IDs, structured logs and trace support |
| Local reranker is too slow | Make reranking configurable and benchmark it; use a lightweight model or documented fallback |
| Provider API unavailable or expensive | Add mock/deterministic test mode; make model configurable; never require paid calls for unit tests |
| Five-day target is exceeded | Follow P0 sequence in Implementation Plan; defer all P1 features |

## 15. Demo acceptance checklist

A reviewer should be able to:

- Start the application using the documented Docker Compose command.
- Load seeded customers, tickets, logs and knowledge documents.
- Open the expired-credential scenario and analyse it.
- Inspect customer-context evidence separately from retrieved document evidence.
- See hybrid retrieval, fusion and reranking details in diagnostics/logs.
- Inspect diagnosis, citations, recommended steps and draft response.
- See the system abstain on the insufficient-evidence scenario.
- Approve or reject a safe simulated action.
- Verify that approval and execution are recorded in the audit log.
- Run the evaluation suite and inspect actual metrics.
- Run automated tests, including tenant-isolation and approval-safety tests.

## 16. Definition of done

The MVP is done when all P0 requirements are implemented, the four seeded scenarios are reproducible, the end-to-end demo works from a clean local setup, automated tests pass, evaluation results are documented honestly, and the README explains the architecture, limitations and run commands.
