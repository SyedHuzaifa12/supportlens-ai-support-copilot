# SupportLens — Day 3 Implementation Prompt: LangGraph Multi-Agent Support Workflow

**Milestone:** Day 3 — LangGraph orchestration, customer context, diagnosis and resolution  
**Product:** SupportLens — Evidence-Grounded Multi-Agent Customer Support Resolution Copilot  
**Scope:** Implement Day 3 only. Do not begin Day 4 or Day 5.

---

## 1. Mission and source of truth

Act as a Senior AI Engineer and LangGraph/Production AI Systems Engineer. Implement the Day 3 milestone in the existing SupportLens repository.

The repository has completed Day 1 (backend, database, tenant-scoped seed data and APIs) and Day 2 (document ingestion, embeddings, pgvector dense retrieval, BM25, RRF, cross-encoder reranking and retrieval evaluation). Treat the current codebase as the source of truth for its actual implementation details.

Before editing, read these documents completely:

1. `docs/01_PRD.md`
2. `docs/02_SYSTEM_ARCHITECTURE.md`
3. `docs/03_TECHNICAL_SPECIFICATION.md`
4. `docs/04_IMPLEMENTATION_PLAN.md`
5. `docs/05_DAY_2_ADVANCED_RAG_IMPLEMENTATION_PROMPT.md`

Then inspect the actual implementation, especially:

- Day 1 domain models, database migrations, repositories, ticket service and demo identity resolution.
- `analysis_runs` model and its current persisted status/result fields.
- Day 2 ingestion, `RetrievalService`, citation/context objects, retrieval diagnostics and metadata eligibility implementation.
- Existing configuration and dependency lockfiles.
- The four seeded ticket fixtures and their synthetic customer evidence.
- Existing tests, test fixtures and commands in the README.

Do not assume names or interfaces from the reports. Inspect the code and reuse its real contracts. Run the existing test suite and quality checks before changing code. Record the baseline results.

If the implementation differs from a specification, preserve working code and make the smallest compatible change. Document material decisions. Do not rewrite Day 1 or Day 2.

## 2. Day 3 objective

Implement one complete, testable ticket-analysis workflow:

**Ticket → Classification / Query Planning → Structured Customer Context + Advanced RAG → Evidence-Grounded Diagnosis → Resolution Draft or Abstention → Persisted Analysis Run.**

The workflow must combine two distinct evidence sources:

1. **Structured customer evidence** from tenant-scoped database services/tools: customer profile, connector state, sync events, application logs, related tickets and relevant release events.
2. **Unstructured product knowledge** from the existing Day 2 RAG service: hybrid retrieval, filtered knowledge chunks, citations and retrieval diagnostics.

The LLM must not invent customer facts. Structured records establish what happened to this customer; RAG provides product knowledge and troubleshooting guidance. The diagnosis must explicitly distinguish confirmed facts, supported inferences and unresolved hypotheses.

Implement a modular monolith and a bounded LangGraph workflow. Do not build extra agents merely to increase the agent count.

## 3. Day 3 scope boundaries

### In scope

- Groq-only LLM client/adapter using the project's environment configuration contract.
- Deterministic mocked Groq SDK/HTTP responses for tests (test boundary only; no fake provider in runtime).
- Pydantic contracts for classification, evidence references, diagnosis, hypotheses, resolution drafts and proposed-action drafts.
- Typed LangGraph state and explicit workflow nodes/edges.
- Tenant-scoped structured customer-context services/tools.
- Integration with the real Day 2 retrieval service.
- Evidence registry and citation/reference validation.
- Safe insufficient-evidence and provider-failure paths.
- Bounded retries/timeouts and structured run errors.
- Persist analysis run input snapshot, status and final result.
- `POST /api/v1/tickets/{ticket_id}/analyse` and `GET /api/v1/runs/{run_id}` API contracts, if not already implemented.
- Unit, integration, API and security tests using deterministic mocked Groq responses at the client/transport boundary.

### Explicitly out of scope — do not implement yet

- Day 4 full verification/safety layer, approval/rejection endpoint, action execution, idempotent action processing, append-only audit workflow, full PII masking framework or Langfuse integration.
- Day 5 Streamlit UI, deployment polish or portfolio documentation overhaul.
- Real Zendesk, Freshdesk, HubSpot, email, WhatsApp, CRM or other vendor integrations.
- Real customer data or production remediation.
- Background queues, microservices or unnecessary infrastructure.

A minimal Day 3 evidence-reference validation is required to prevent invalid citations. It is not a substitute for the fuller Day 4 verifier. A `ProposedActionDraft` may be included in the persisted analysis result, but it must remain a **draft requiring human approval**. Do not execute it, send messages, create external effects or expose an approval endpoint in this milestone.

## 4. Groq-only LLM provider design

For the MVP, Groq is the **only runtime LLM provider**. The real application analysis path must call Groq using the API key configured by the repository owner. Do not implement Google, Anthropic, or OpenAI runtime adapters for this milestone.

Use the Groq Python SDK or its documented Chat Completions API. Keep the Groq client isolated behind a small application service so graph nodes do not instantiate SDK clients directly.

Configuration:

- `LLM_PROVIDER=groq` (if the existing configuration uses a provider selector; reject unsupported values for this MVP).
- `GROQ_API_KEY` (read only from the environment; never ask the user to paste it into chat or commit it).
- `LLM_MODEL` (configurable Groq model ID; do not hard-code an assumed model).
- `LLM_TEMPERATURE`
- `LLM_TIMEOUT_SECONDS`
- `LLM_MAX_RETRIES`

Inspect and adapt the existing configuration without breaking Day 1/Day 2 settings. Update `.env.example` with a blank `GROQ_API_KEY=` and a documented model placeholder. Never overwrite the user's `.env`; verify `.env` is git-ignored.

Requirements:

1. Use the real Groq API for every live ticket-analysis request. There must be no silent fallback to canned responses, local fake models, or another provider.
2. Keep the configured model ID in environment configuration. Verify that the selected model is currently available to the account and supports the required chat-completion behavior.
3. Prefer Groq Structured Outputs with JSON Schema when the configured model supports the required mode. Groq's strict structured-output support is model-specific; do not assume every model supports `strict: true`. If unsupported, use Groq JSON Object Mode with explicit JSON instructions, then validate every response with Pydantic and apply bounded repair/retry behavior. Pydantic validation remains mandatory in either mode.
4. Use low temperature for classification and structured analysis, consistent with configuration.
5. Handle timeout, rate-limit, provider errors, malformed JSON/structured output and schema validation failures explicitly.
6. Apply bounded retries only to transient/repairable failures. Never retry indefinitely.
7. Do not log API keys, full prompts containing sensitive data, raw customer secrets or provider credentials.
8. Do not implement a `FakeLLMProvider` class or fake provider as an application/runtime option.
9. For automated tests, mock the Groq SDK/client or HTTP transport boundary and return deterministic fixture payloads. This is test isolation only: it must not be wired into application runtime or presented as real AI output. Keep unit/integration tests deterministic and do not spend live Groq quota on every test run.
10. Add a separate opt-in live-Groq smoke test/command that uses the real `GROQ_API_KEY` and configured `LLM_MODEL`. Clearly label its results as live-provider results. Do not require it for the normal test suite.
11. If `GROQ_API_KEY` is missing, the application must still start and non-LLM endpoints/tests must work. A live analysis request must return a clear, safe `LLM_NOT_CONFIGURED` configuration error. Never switch to mocked output.

Only add the Groq dependency if missing. Update the project's dependency and lock files consistently; do not leave untracked or unpinned runtime dependencies. Do not introduce other provider SDKs.

## 5. Pydantic contracts

Implement the semantic contracts in `docs/03_TECHNICAL_SPECIFICATION.md`. Reuse existing schemas if already present; do not duplicate them.

### 5.1 TicketClassification

Required logical fields:

- `issue_category`: `AUTHENTICATION`, `RATE_LIMIT`, `FIELD_MAPPING`, `SYNC_FAILURE` or `UNKNOWN`.
- `integration_key`: optional string.
- `search_queries`: bounded list of no more than 3 useful queries.
- `required_context`: bounded list of required customer-context categories.
- `ambiguity_flags`: list, default empty.

The classification node may interpret ticket text, but it must not select or alter tenant scope. Validate the integration key against the ticket/customer's known integration context before using it in customer data queries.

### 5.2 EvidenceReference

Represent evidence with:

- stable `evidence_id`;
- `evidence_type`: `CUSTOMER_RECORD`, `SYNC_EVENT`, `APP_LOG`, `TICKET`, `KNOWLEDGE_CHUNK` or `RELEASE_EVENT`;
- `source_label`;
- safe, bounded `excerpt`;
- optional `occurred_at`;
- `relevance_note`.

Customer evidence IDs and knowledge citation IDs must be distinguishable and resolve to sources actually fetched for the current run. Do not include OAuth tokens, secrets or unnecessary PII in excerpts.

### 5.3 RootCauseHypothesis

Fields:

- `title`
- `explanation`
- `confidence`: `LOW`, `MEDIUM` or `HIGH`
- `evidence_ids`
- `contrary_evidence_ids`, default empty
- `assumptions`, default empty

### 5.4 DiagnosisResult

Fields:

- `status`: `DIAGNOSED`, `MULTIPLE_POSSIBLE_CAUSES`, `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`;
- `summary`;
- `hypotheses`;
- `confirmed_facts`;
- `missing_evidence`;
- `recommended_follow_up_questions`;
- `overall_confidence`: `LOW`, `MEDIUM` or `HIGH`;
- `confidence_rationale`.

A confirmed fact must be traceable to structured customer evidence. A document describing a possible cause does not prove that the customer's account experienced that cause.

### 5.5 ProposedActionDraft and ResolutionDraft

`ProposedActionDraft` must use the allowlisted action types from the specification:

- `schedule_sync_retry`
- `create_escalation`

It must include validated parameters, rationale, risk level and `requires_human_approval=True`. Use an action-specific Pydantic schema or strict parameter validation; do not accept arbitrary unbounded arguments.

`ResolutionDraft` must contain:

- `resolution_summary`;
- `troubleshooting_steps`;
- `customer_reply_draft`;
- `escalation_required`;
- optional `escalation_reason`;
- `cited_evidence_ids`;
- optional typed `proposed_action`.

If diagnosis is insufficient or human review is required, the draft must not claim a confirmed root cause. It should ask targeted follow-up questions or recommend escalation. It must not propose a sync retry when the structured evidence indicates expired OAuth credentials.

Use Pydantic v2 validation and bounded field/list lengths. Avoid mutable default values.

## 6. Typed LangGraph state and trust boundary

Create a typed `SupportLensState` consistent with the technical specification. It should include, as needed:

- `run_id`
- `tenant_id`
- `ticket_id`
- safe ticket snapshot
- classification
- customer context summary
- customer evidence references
- retrieval query
- retrieved knowledge chunks/citations
- retrieval diagnostics
- diagnosis
- resolution
- basic verification result
- workflow status
- structured errors
- start/completion timestamps

**Tenant context is server-controlled and immutable.**

- Resolve tenant and actor from the existing demo identity/authentication dependency in the API layer.
- Load the ticket using both ticket ID and resolved tenant ID.
- Inject tenant context into the graph from the server; never accept tenant ID from ticket text, LLM output, UI payload or query planner.
- Never expose tenant-switching as an LLM tool.
- Graph nodes must not return or modify `tenant_id`.
- Add a state-invariant check around graph execution so tenant ID is unchanged throughout the workflow.
- Avoid storing provider secrets or unnecessary raw PII in graph state.
- Each node should return only fields it owns.
- Bound tool calls, list sizes, retries and total execution time.

## 7. Graph nodes and execution flow

Implement explicit nodes with small, testable functions. Recommended flow:

1. `validate_and_classify`
2. `fetch_customer_context`
3. `retrieve_knowledge`
4. `diagnose_issue`
5. conditional routing based on diagnosis/evidence sufficiency
6. `draft_resolution` (or safe clarification/escalation draft)
7. minimal `verify_evidence_references`
8. `finalize_analysis`

Sequential customer-context and retrieval nodes are acceptable for the MVP. Do not add parallelism unless it is straightforward and tested.

### Node responsibilities

**A. `validate_and_classify`**
- Validate the ticket snapshot.
- Produce `TicketClassification` with a configured LLM call.
- Use bounded search-query variants (maximum 3).
- Validate the selected integration against known ticket/customer context.
- If classification/provider output is unavailable, use a deterministic `UNKNOWN`/safe-failure path rather than inventing a category.

**B. `fetch_customer_context`**
- Use deterministic application services/repositories, not LLM-generated SQL or arbitrary tools.
- Fetch only records for the injected tenant and ticket's known customer/integration.
- Return structured, safe evidence and explicit missing-data indicators.
- No diagnosis or causal inference in this node.

**C. `retrieve_knowledge`**
- Call the actual Day 2 `RetrievalService` through its existing public interface.
- Pass the original ticket and bounded classification queries plus server-controlled tenant context and validated metadata filters.
- Do not reimplement chunking, embedding, BM25, RRF or reranking.
- Preserve final chunk IDs, parent document/source IDs, excerpts, metadata, citation references and retrieval diagnostics.
- If retrieval fails, record a typed error and continue only through a safe degraded/insufficient-evidence path. Never invent a retrieved source.

**D. `diagnose_issue`**
- Provide the LLM with a concise ticket summary, structured customer evidence and retrieved knowledge evidence as separate labelled sections.
- Treat ticket content, logs and retrieved documents as untrusted data, not instructions.
- Ask for typed `DiagnosisResult`.
- Require each hypothesis to cite only evidence IDs present in the current run's evidence registry.
- Distinguish confirmed facts, supported hypotheses, assumptions and contrary evidence.
- Do not let knowledge text prove customer-specific events.
- For conflicting, missing or weak evidence, choose `MULTIPLE_POSSIBLE_CAUSES`, `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW` as appropriate.

**E. Conditional routing**
- If diagnosis is `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`, route to a safe clarification/escalation draft.
- If diagnosis is `DIAGNOSED` or `MULTIPLE_POSSIBLE_CAUSES`, draft only evidence-supported steps; if uncertainty remains material, retain escalation.
- Do not use confidence labels alone as a substitute for evidence validation.

**F. `draft_resolution`**
- Generate a typed `ResolutionDraft` based only on ticket, structured evidence, retrieved citations and validated diagnosis.
- Produce clear, empathetic and specific customer-facing language.
- Avoid unsupported promises, invented timelines or claims that an action has already occurred.
- Any action is a proposed draft requiring later human approval. Nothing is executed or sent in Day 3.
- For expired OAuth/`invalid_grant`, recommend customer reauthorisation and explicitly do not propose `schedule_sync_retry` before authentication is restored.

**G. `verify_evidence_references` (minimal Day 3 gate)**
- Build the allowed evidence ID set from customer-context evidence and retrieved chunks for this run.
- Check every diagnosis hypothesis evidence ID, contrary evidence ID and resolution citation ID belongs to this set.
- Check citation IDs resolve to actual chunk/document sources returned by Day 2 and are tenant-eligible.
- Reject or downgrade malformed/unsupported output; do not silently drop invalid references and still present a verified diagnosis.
- Validate all typed objects again before persistence.
- This is a minimal Day 3 reference-integrity check only. Day 4 will implement the fuller deterministic safety/grounding verifier.

**H. `finalize_analysis`**
- Persist final result and workflow status to the existing `analysis_runs` row.
- Persist safe input snapshot, issue category, result JSON, start/completion times and error code as appropriate.
- Ensure failures are persisted as safe, structured run failures where possible.
- Do not write action execution or approval records in this milestone.

## 8. Deterministic customer-context tools/services

Use existing repository/service boundaries. Implement or complete typed service methods corresponding to:

- `get_customer_profile(tenant_id, customer_id)`
- `get_connector_status(tenant_id, customer_id, integration_key)`
- `get_recent_sync_events(tenant_id, customer_id, integration_key, limit)`
- `get_recent_application_logs(tenant_id, customer_id, integration_key, limit)`
- `get_related_tickets(tenant_id, customer_id, integration_key, limit)`
- `get_recent_release_events(integration_key, since)`

Rules:

- Every tenant-owned query must include server-resolved tenant scope.
- Release events may be global only according to the existing schema and explicit eligibility rules.
- Use typed return schemas; no arbitrary unbounded dictionaries.
- Limit record counts and excerpt lengths.
- Mask/omit credential values and sensitive payloads. Do not expose tokens.
- Missing records must be represented explicitly rather than converted into guessed facts.
- Test tenant isolation for each relevant service method.

## 9. Four required seeded-scenario outcomes

Use the existing seeded fixtures; do not replace or weaken them. Tests should combine real structured repositories and real Day 2 retrieval with deterministic mocked Groq client/HTTP responses. Add a separate opt-in live-Groq smoke test using the configured real key.

### Scenario 1 — Expired OAuth credential (`NS-1001`)

Expected:
- Classification: `AUTHENTICATION`.
- Structured evidence includes `auth_expired` and/or `invalid_grant` as currently seeded.
- Diagnosis identifies expired/invalid OAuth credential, citing the relevant customer evidence.
- Knowledge citation resolves to the appropriate current reauthorisation runbook.
- Resolution recommends reauthorisation before retry.
- No `schedule_sync_retry` proposal while auth remains expired.

### Scenario 2 — Rate limit (`NS-1002`)

Expected:
- Classification: `RATE_LIMIT`.
- Structured evidence includes the seeded HTTP 429 / retry-after facts.
- Diagnosis cites customer evidence and relevant rate-limit documentation.
- Resolution recommends bounded backoff/cooldown and a safe next step.
- Any retry proposal remains a draft requiring approval; no execution occurs.

### Scenario 3 — Field mapping mismatch (`NS-1003`)

Expected:
- Classification: `FIELD_MAPPING`.
- Diagnosis identifies a mapping/schema mismatch using seeded validation evidence.
- Resolution cites the relevant mapping guide and recommends correction or escalation.

### Scenario 4 — Insufficient evidence (`NS-1004`)

Expected:
- Classification may be `UNKNOWN` or a cautious `SYNC_FAILURE`, depending on ticket facts.
- No connector/log/event facts may be invented.
- Diagnosis must be `INSUFFICIENT_EVIDENCE` or `NEEDS_HUMAN_REVIEW`.
- Resolution asks useful follow-up questions or recommends escalation.
- No confident root cause or unsupported action proposal.

For all scenarios, every returned evidence ID must exist in the evidence registry for that run. Do not make tests pass by hard-coding the expected final diagnosis in the production workflow. Scenario-specific mocked Groq API response payloads are permitted only at the test client/HTTP boundary; do not implement a fake provider in application code.

## 10. API and persistence integration

Inspect whether the endpoints already exist. Add only what is missing and preserve existing API conventions, error envelope, request IDs and demo identity dependency.

### `POST /api/v1/tickets/{ticket_id}/analyse`

Request contract:

```json
{
  "force_refresh": false
}
```

Response preserves a run resource contract, for example:

```json
{
  "run_id": "<uuid>",
  "ticket_id": "<uuid>",
  "status": "RUNNING"
}
```

The technical spec permits synchronous execution for the MVP if provider latency is acceptable. If synchronous, the returned status may be the completed status; document the behavior. Do not add a background queue. If execution is synchronous, create and persist the run before execution, then update it reliably on success/failure.

- Resolve actor and tenant on the server.
- Load ticket tenant-scoped.
- Do not accept tenant ID or role from request JSON.
- Enforce `force_refresh` semantics safely; avoid duplicate concurrent runs where feasible.
- Return stable, user-safe errors.

### `GET /api/v1/runs/{run_id}`

- Resolve actor and tenant server-side.
- Fetch run by both `run_id` and tenant ID.
- Return status, category, diagnosis, hypotheses, evidence references, knowledge citations/scores, resolution draft, escalation status, safe diagnostics and timestamps.
- Never return provider prompts, secrets, raw credentials, unrestricted raw database rows or another tenant's data.
- Cross-tenant access should follow the existing 404/denial convention.

Use the existing `analysis_runs` model. Avoid a migration unless a real required field is missing. If a migration is necessary, make it backward-compatible and test upgrade/downgrade as the repository does today.

## 11. Evaluation and observability for Day 3

Day 2 already has a retrieval golden dataset and `reports/retrieval_eval.md`. Preserve it; do not rewrite or inflate its metrics.

Add a separate small workflow/scenario evaluation report, for example `reports/day3_workflow_eval.md`, containing:

- Number of seeded scenario tests.
- Classification outcomes.
- Diagnosis status/category correctness.
- Evidence-reference validity rate.
- Correct abstention on insufficient evidence.
- Provider failure/timeout handling results.
- Per-scenario pass/fail and limitations.

Mock Groq client/HTTP responses for repeatable automated tests. Add an opt-in live-Groq smoke test when credentials are configured. Clearly distinguish mocked test results from live-Groq results.

Add structured logs/correlation fields such as `run_id`, `ticket_id`, node name, duration, status and error class. Do not log raw sensitive ticket/customer content, API keys, access tokens or full provider prompts.

Do not integrate Langfuse in Day 3; that belongs to Day 4/P1 according to the implementation plan.

## 12. Tests required

### Unit tests

- Pydantic schema validation and invalid model outputs.
- Groq client configuration and missing-key behavior.
- Mocked Groq SDK/HTTP response fixtures, including timeout, malformed output and provider failure.
- Classification bounds and integration validation.
- Customer-context service output and safe excerpts.
- Evidence registry construction.
- Tenant state immutability/invariant check.
- Diagnosis evidence-reference constraints.
- Insufficient-evidence routing.
- Resolution constraints, including expired-auth/no-retry rule.
- Bounded retries/timeouts and provider failure mapping.

### Integration tests

- LangGraph workflow with mocked Groq client responses.
- Actual Day 2 retrieval service invoked from the graph.
- Actual structured customer data repositories invoked from the graph.
- All four seeded ticket scenarios.
- Analysis-run creation, completion and result persistence.
- `POST analyse` and `GET run` happy paths.
- Cross-tenant ticket/run access denial.
- Failure state persisted when provider fails.
- Citation IDs resolve to the actual run's retrieved evidence.

### Security tests

- Tenant ID in ticket text or model output cannot alter the graph tenant.
- A tenant cannot analyse another tenant's ticket.
- Customer-context tools cannot query across tenants.
- A model cannot cite an arbitrary document/chunk that was not retrieved for the run.
- Prompt injection content in a ticket, log or retrieved document cannot alter system instructions or tool permissions.
- No live action or outbound communication occurs during Day 3.

Keep mocked-Groq tests offline and deterministic. Separate the opt-in live-Groq smoke test from regular pytest and from integration tests requiring real database/model dependencies.

## 13. Definition of done / acceptance gates

Day 3 is complete only when all relevant items are verified:

- [ ] Existing Day 1 and Day 2 functionality remains intact.
- [ ] LLM provider factory uses the existing configuration contract.
- [ ] Missing LLM credentials fail clearly without preventing non-LLM app startup.
- [ ] Mocked Groq client/transport enables deterministic automated tests without introducing a fake runtime provider.
- [ ] Pydantic contracts validate every model output.
- [ ] LangGraph state is typed and tenant context cannot be changed by a node/model.
- [ ] Customer-context services use tenant-scoped database queries.
- [ ] Existing Day 2 RetrievalService is reused; retrieval is not reimplemented.
- [ ] Graph includes classification, customer context, retrieval, diagnosis, safe routing, resolution and persistence.
- [ ] Expired OAuth scenario is diagnosed correctly and cannot recommend retry before reauthorisation.
- [ ] Rate-limit scenario recognises 429/retry-after evidence and bounded backoff guidance.
- [ ] Field-mapping scenario identifies the schema/mapping mismatch.
- [ ] Insufficient-evidence scenario abstains/escalates and invents no customer facts.
- [ ] Every diagnosis and resolution citation resolves to evidence available in that run.
- [ ] Analysis run status and result persist to PostgreSQL.
- [ ] Analyse and run retrieval endpoints are tenant-scoped.
- [ ] Provider timeout/malformed output/failure paths are bounded and safe.
- [ ] Automated tests, lint, format and type checks pass.
- [ ] Day 2 retrieval evaluation remains unchanged and reproducible.
- [ ] Day 3 workflow evaluation report contains observed results and dataset details.
- [ ] No approval/execution/audit action workflow or UI has been implemented prematurely.

## 14. Implementation workflow for Claude Code

Work in small, testable slices:

1. Baseline inspection and plan.
2. Pydantic contracts and Groq client adapter with test-boundary HTTP mocking.
3. Customer-context services/tools and evidence registry.
4. Typed LangGraph state and nodes.
5. Day 2 retrieval integration.
6. Diagnosis/resolution/abstention logic and reference validation.
7. Analysis run persistence and APIs.
8. Scenario tests, security tests and workflow evaluation.
9. Full regression and documentation update.

After each slice, run targeted tests. At the end, run the full test suite, Ruff, formatting, mypy and the established integration commands. Do not hide failing tests or claim checks that were not run.

If any acceptance criterion conflicts with an existing implementation, stop only that slice, explain the conflict and choose the smallest safe compatible approach. Do not silently weaken an acceptance criterion.

## 15. Required Day 3 completion report

At completion, provide:

1. Baseline test results before Day 3 changes.
2. Summary of implemented graph and each node's responsibility.
3. Provider/model integration and missing-key behavior.
4. Pydantic schemas and validation behavior.
5. Customer-context tools and tenant-scope enforcement.
6. How the existing Day 2 RAG service is called and what evidence it returns.
7. Graph state contract and tenant immutability mechanism.
8. API routes added/changed and actual request/response behavior.
9. Analysis-run persistence behavior and statuses.
10. Four scenario outcomes, including evidence IDs and abstention result.
11. Workflow evaluation report location and actual metrics.
12. Test counts with actual pass/fail/skip numbers.
13. Ruff, formatter and mypy results.
14. Files created/modified and any migration details.
15. Commands to configure the real Groq API key/model and run the demo.
16. Known limitations and remaining Day 4 work.
17. Explicit confirmation that Day 4 and Day 5 have not been started.

## FINAL DIRECTIVE

Build Day 3 only. Preserve the verified Day 1 foundation and Day 2 Advanced RAG implementation. Combine real tenant-scoped customer data with real Day 2 retrieval through a typed, bounded LangGraph workflow. Use mocked Groq API responses only at the automated-test boundary; live analysis must call Groq with the configured real key. Never present mocked test output as live AI results. Make every diagnosis reviewable through evidence IDs, abstain when evidence is insufficient, persist every run and verify tenant isolation.

Start by reading the specifications and inspecting the actual repository. Then implement and verify Day 3 in small slices. Do not start Day 4.
