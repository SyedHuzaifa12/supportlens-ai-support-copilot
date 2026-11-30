/**
 * Explanatory content for the Architecture page. Static, documentation-backed (backend source, docs/12,
 * docs/14 and the reports under backend/reports) — none of it is a live measurement or a live configuration
 * read. Corrected from the prototype where it was inaccurate (see docs/15).
 */
import type { IconName } from '../../components/Icon';
import type { Tone } from '../../lib/labels';

export type ArchKind = 'llm' | 'det' | 'opt' | 'human' | 'input' | 'infra' | 'planned' | 'data';

/**
 * Default-state label of a component.
 * on = implemented and active in the default configuration; off = implemented but optional, off by default;
 * mode = supervisor mode only; demo = demo-only boundary; notimpl = not implemented.
 */
export type ArchDefault = 'on' | 'off' | 'mode' | 'demo' | 'notimpl';

export interface ArchEntry {
  name: string;
  kind: ArchKind;
  def?: ArchDefault;
  glyph?: string;
  what: string;
  input?: string[];
  output?: string[];
  tech?: string[];
  never?: string[];
  note?: string;
  eval?: string;
  demo?: string;
  list?: [string, string][];
}

export const KIND_LABEL: Record<ArchKind, string> = {
  llm: 'LLM worker',
  det: 'Deterministic code',
  opt: 'Optional LLM · off by default',
  human: 'Human decision',
  input: 'Entry point',
  infra: 'Platform component',
  planned: 'Not implemented',
  data: 'Data',
};

export const DEF_PILL: Record<ArchDefault, [Tone, IconName, string]> = {
  on: ['b-ok', 'checkCircle', 'Implemented · active by default'],
  off: ['b-violet', 'minus', 'Implemented · optional, off by default'],
  mode: ['b-violet', 'route', 'Supervisor mode only · off by default'],
  demo: ['b-outline', 'database', 'Demo-only boundary'],
  notimpl: ['b-dashed', 'clock', 'Not implemented'],
};

/** Legend chips at the top of the page. */
export const CLAIM: Record<ArchDefault, [Tone, IconName, string]> = {
  on: ['b-ok', 'check', 'Implemented · active by default'],
  off: ['b-violet', 'minus', 'Optional · off by default'],
  mode: ['b-violet', 'route', 'Supervisor mode only'],
  demo: ['b-outline', 'database', 'Demo-only boundary'],
  notimpl: ['b-dashed', 'clock', 'Not implemented'],
};

/** The six read-only tools of the optional Evidence Agent (exact implemented names). */
export const TOOLS: [string, string][] = [
  ['get_integration_status', 'Current connector health and last successful sync'],
  ['get_sync_events', 'Recent sync attempts for the ticket’s customer and integration'],
  ['get_credential_state', 'Credential validity and expiry — never the secret'],
  ['get_rate_limit_state', 'Rate-limit state and cooldown hints'],
  ['search_application_logs', 'Relevant application log entries, redacted'],
  ['find_related_tickets', 'Same-tenant tickets with a matching signature'],
];

export const ARCH: Record<string, ArchEntry> = {
  intake: {
    name: 'Ticket intake',
    kind: 'input',
    def: 'on',
    glyph: 'TK',
    what: 'An engineer opens a ticket and starts an analysis. The API creates an analysis run bound to the ticket’s tenant before any worker runs.',
    input: [
      'Ticket ID from the engineer’s request',
      'Tenant and role, resolved on the server from the demo identity',
    ],
    output: ['Analysis run record with a run ID', 'Immutable run context: tenant, customer, ticket'],
    tech: ['FastAPI', 'Pydantic', 'PostgreSQL'],
    never: [
      'Accept a tenant or role from the browser (such a field is a 422)',
      'Start the workflow without a persisted run',
    ],
    demo: 'Run analysis calls POST /api/v1/tickets/{id}/analyse, which runs synchronously and returns a terminal run.',
  },
  triage: {
    name: 'Triage Agent',
    kind: 'llm',
    def: 'on',
    glyph: 'TR',
    what: 'Validates the ticket and classifies the issue — category and candidate integration — with up to three search queries and the context it needs. The integration is checked against the customer’s real integrations before use.',
    input: ['Ticket text and metadata', 'Server-injected run context'],
    output: [
      'Typed classification (validated Pydantic schema)',
      'Search queries and required context categories',
    ],
    tech: [
      'Groq LLM via server-side adapter',
      'Pydantic structured output',
      'LangGraph node (validate_and_classify)',
    ],
    never: ['Call tools or read customer data', 'Choose or change tenant scope', 'Propose or run actions'],
    note: 'A malformed classification degrades to UNKNOWN and the run continues; it is recorded in the run.',
  },
  evidence: {
    name: 'Customer evidence',
    kind: 'det',
    def: 'on',
    glyph: 'CE',
    what: 'Assembles the customer’s operational context with fixed, code-defined, tenant-scoped reads. Each record becomes an evidence item with a stable ID.',
    input: ['Triage classification', 'Server-injected tenant and customer scope'],
    output: ['Redacted customer evidence items (shown as E1, E2, … in the UI)'],
    tech: ['Tenant-scoped repositories', 'PostgreSQL', 'Secret and PII masking'],
    never: [
      'Read another tenant’s data',
      'Write or change customer data',
      'Expose secrets or token material',
    ],
  },
  evidence_agent: {
    name: 'Evidence Agent',
    kind: 'opt',
    def: 'off',
    glyph: 'EA',
    what: 'When enabled, an LLM chooses which of the six read-only tools to call, in bounded rounds, on top of a deterministic floor. The server validates and executes every call.',
    input: ['Triage classification', 'Catalogue of the six allowlisted tools'],
    output: [
      'Tool requests — validated and executed by the server',
      'Tool-call trace (tool_calls[]) and the fallback_used flag',
    ],
    tech: ['Groq native tool calling', 'Six read-only tools', 'Schema-validated, clamped arguments'],
    never: [
      'Call a tool outside the allowlist — it is blocked',
      'Set tenant or customer arguments — the server injects them',
      'Repeat an identical call',
      'Write data or run actions',
    ],
    note: 'If tool planning fails, a deterministic fallback runs and fallback_used is recorded in the run.',
    eval: 'Live tool calling validated for invariants only (2 opt-in tests, 4 requests, about 5.3k tokens on one ticket). No answer-quality gain has been measured.',
  },
  knowledge: {
    name: 'Hybrid RAG',
    kind: 'det',
    def: 'on',
    glyph: 'KR',
    what: 'Retrieves eligible knowledge: filters by tenant visibility, integration, product version and effective date, fuses dense and BM25 rankings with Reciprocal Rank Fusion, then reranks with a cross-encoder.',
    input: [
      'Triage search queries',
      'Eligibility filters from the run context (as-of date, integration, product version)',
    ],
    output: ['Ranked knowledge chunks (production default: top 5), shown as K1, K2, … in the UI'],
    tech: [
      'BAAI/bge-small-en-v1.5 (384-dim)',
      'pgvector',
      'BM25',
      'RRF (k = 60)',
      'cross-encoder/ms-marco-MiniLM-L-6-v2',
    ],
    never: [
      'Return superseded, future-dated or other-tenant documents',
      'Cite a chunk that doesn’t resolve to a stored source',
    ],
  },
  knowledge_agent: {
    name: 'Knowledge Agent',
    kind: 'opt',
    def: 'off',
    glyph: 'KA',
    what: 'When enabled and the first retrieval is weak, rewrites the query once and makes one additional retrieval attempt through the same hybrid retrieval service. The rewrite has no field for a filter, tenant or version, so it cannot change retrieval scope.',
    input: ['Original queries and their retrieval results'],
    output: [
      'At most one rewritten query',
      'At most one additional ranked result set, merged with the first',
    ],
    tech: ['Groq LLM', 'The same hybrid retrieval service'],
    never: [
      'Rewrite or retry more than once',
      'Bypass eligibility filters',
      'Use a second retrieval implementation',
    ],
    eval: 'Phase 2 held-out evaluation (30 queries, live, run once): 0 weak retrievals, 0 model calls, no gain — so it stays off.',
  },
  diagnosis: {
    name: 'Diagnosis Agent',
    kind: 'llm',
    def: 'on',
    glyph: 'DX',
    what: 'Forms an evidence-grounded diagnosis that separates confirmed facts from hypotheses and missing evidence — or abstains when the evidence is insufficient.',
    input: ['Customer evidence', 'Knowledge citations', 'Triage classification'],
    output: [
      'Status: diagnosed, multiple possible causes, insufficient evidence or needs human review',
      'Overall confidence label (LOW / MEDIUM / HIGH) — a label, not a calibrated probability',
      'Confirmed facts, hypotheses, contrary evidence and missing evidence, each with evidence IDs',
    ],
    tech: ['Groq LLM', 'Pydantic structured output with consistency rules'],
    never: [
      'Cite evidence outside this run',
      'Confirm a customer fact from documentation alone',
      'Propose or run actions',
    ],
  },
  critic: {
    name: 'Critic Agent',
    kind: 'opt',
    def: 'off',
    glyph: 'CR',
    what: 'When enabled, challenges the diagnosis. UNCERTAIN lowers confidence in code; CONTRADICTED forces exactly one revision, which must pass the grounding checks or the diagnosis becomes NEEDS_HUMAN_REVIEW.',
    input: ['Diagnosis with its cited evidence'],
    output: ['A verdict with challenged claims', 'At most one revision'],
    tech: ['Groq LLM (never handed to the fallback provider)'],
    never: ['Request more than one revision', 'Add evidence of its own', 'Override the Grounding Verifier'],
    eval: 'P4.3 live on/off comparison was inconclusive: halted by a rate limit after 3 of the 8 pre-registered minimum pairs. Neither a benefit nor its absence is shown, so it stays off.',
  },
  resolution: {
    name: 'Resolution / Clarification Agent',
    kind: 'llm',
    def: 'on',
    glyph: 'RS',
    what: 'Drafts supported next steps, a customer reply and at most one allowlisted simulated action — or, when the diagnosis abstains, a clarification request instead of a fix.',
    input: ['Diagnosis with cited evidence', 'Action allowlist and support policies'],
    output: [
      'Resolution summary, troubleshooting steps and a reply draft',
      'Escalation recommendation',
      'An optional proposed simulated action',
    ],
    tech: ['Groq LLM', 'Pydantic structured output'],
    never: [
      'Execute actions',
      'Send messages to customers',
      'Name record IDs — the server fills them in from trusted context',
    ],
  },
  verifier: {
    name: 'Grounding Verifier',
    kind: 'det',
    def: 'on',
    glyph: 'GV',
    what: 'Deterministic checks that every cited evidence ID exists in this run’s evidence registry, is visible to the tenant and points to eligible documents, plus rule-based claim checks. The outcome is VERIFIED, DOWNGRADED (visibly lowered or an action removed) or WITHHELD.',
    input: ['Diagnosis and resolution drafts', 'This run’s evidence registry, re-read from the database'],
    output: ['Disposition, issues, passed checks and policy adjustments'],
    tech: ['Deterministic Python checks'],
    never: ['Generate new content', 'Be skipped by any route'],
    note: 'These are provenance, visibility and eligibility checks — not a semantic proof that each sentence is entailed by its citation.',
  },
  finalizer: {
    name: 'Finalizer',
    kind: 'det',
    def: 'on',
    glyph: 'FN',
    what: 'Saves the run result, persists a proposed action as pending only if verification passed, and writes the audit events — in one transaction.',
    input: ['Verified run state'],
    output: ['Persisted run', 'Pending proposal (if any)', 'Audit events'],
    tech: ['PostgreSQL', 'Append-only audit records'],
    never: ['Execute actions', 'Change verified content'],
  },
  human: {
    name: 'Human review',
    kind: 'human',
    def: 'on',
    glyph: 'HR',
    what: 'The support engineer reviews the diagnosis and evidence and approves or rejects each proposed simulated action, with a reason.',
    input: ['Verified diagnosis, evidence, draft and proposals'],
    output: ['Approval or rejection with a reason', 'Simulated execution result, if approved'],
    tech: ['React UI', 'FastAPI approval endpoint'],
    never: [
      'Approve from the browser alone — the server re-checks role, tenant, run state, allowlist, policy and the idempotency key',
    ],
  },
  supervisor: {
    name: 'Supervisor',
    kind: 'opt',
    def: 'mode',
    glyph: 'SV',
    what: 'In supervisor mode only, an LLM proposes the next worker — and only at genuine choice points where more than one worker is eligible. A hop with one eligible worker is a policy decision with no model call.',
    input: ['Current run state', 'The eligible next workers'],
    output: ['A proposed next worker, validated by the policy gate'],
    tech: ['Groq LLM (one attempt per decision)', 'LangGraph conditional routing'],
    never: ['Execute tools', 'Authorise or run actions', 'Change tenant scope', 'Bypass verification'],
    note: 'ORCHESTRATION_MODE=deterministic is the documented default: the graph’s edges are fixed and the Supervisor is never called.',
    eval: 'Evaluated with a mocked provider only; no live evaluation and no benefit claimed.',
  },
  policy_gate: {
    name: 'Policy gate',
    kind: 'det',
    def: 'mode',
    glyph: 'PG',
    what: 'Validates every Supervisor proposal against the route allowlist, the worker-step and token budgets, no repeated steps, and the required evidence → diagnosis → verification path. Invalid proposals are rejected.',
    input: ['The Supervisor’s proposed route'],
    output: ['An accepted route or a rejection'],
    tech: ['Deterministic code'],
    never: ['Let a route skip evidence, diagnosis or verification'],
  },
  engineer: {
    name: 'Support engineer',
    kind: 'human',
    def: 'demo',
    what: 'Opens tickets, reads the diagnosis and evidence, copies or edits the reply locally, and is the only party who can approve a simulated action.',
    tech: [
      'Public demo: verified Supabase anonymous session, read-only',
      'Local development: X-Demo-User selector (not authentication)',
    ],
  },
  frontend: {
    name: 'React + Vite + TypeScript',
    kind: 'infra',
    def: 'on',
    what: 'This application: typed API client, investigation workspace and review screens. The browser holds no secrets, business rules or tenant logic.',
    tech: ['React', 'Vite', 'TypeScript'],
    never: [
      'Send tenant scope, role or permission values',
      'Contain provider keys',
      'Show an action as done before the server confirms it',
    ],
  },
  screens: {
    name: 'Product screens',
    kind: 'infra',
    def: 'on',
    what: 'Overview, Tickets, Knowledge, the Investigation workspace and Audit — plus this Architecture page and Evaluation for reviewers.',
  },
  api: {
    name: 'FastAPI endpoints',
    kind: 'infra',
    def: 'on',
    what: 'HTTP endpoints for tickets, run history, analysis runs, proposed actions, approval decisions and per-run audit trails. Services behind them enforce tenant scope and approval rules.',
    tech: ['FastAPI', 'Python'],
    never: ['Trust tenant or role values sent by the browser'],
  },
  validation: {
    name: 'Request validation',
    kind: 'det',
    def: 'on',
    what: 'Typed request and response schemas with unknown fields forbidden. Invalid input is rejected before any service runs, and submitted values are never echoed back.',
    tech: ['Pydantic'],
  },
  identity: {
    name: 'Identity and request context',
    kind: 'det',
    def: 'demo',
    what: 'Public deployments verify a Supabase access token on every request (JWKS, ES256/RS256, issuer, audience, expiry); a verified visitor gets read-only access to the one configured demo tenant. Local development uses the X-Demo-User selector instead. Tenant and role always come from server configuration and records, never from the client.',
    never: ['Take tenant scope or role from the request body'],
  },
  services: {
    name: 'Tenant-scoped services',
    kind: 'det',
    def: 'on',
    what: 'Domain services and repositories that require a tenant scope for every query, including retrieval filters. Another tenant’s record looks exactly like a missing one (404).',
    tech: ['Python services', 'SQLAlchemy repositories'],
  },
  runs: {
    name: 'Analysis run persistence',
    kind: 'infra',
    def: 'on',
    what: 'Creates and serves run records: status, classification, evidence, diagnosis, resolution, verification, retrieval and node timings.',
    tech: ['PostgreSQL'],
  },
  langgraph: {
    name: 'LangGraph workflow',
    kind: 'infra',
    def: 'on',
    what: 'A typed graph state with immutable tenant, customer and run context. Each worker is a node; edges are fixed code by default.',
    tech: ['LangGraph', 'Pydantic'],
  },
  tools: {
    name: 'Six read-only tools',
    kind: 'det',
    def: 'off',
    what: 'The only tools the optional Evidence Agent may call. Arguments are schema-validated, scope is injected by the server and results are redacted.',
    list: TOOLS,
    never: ['Write data', 'Accept tenant or customer arguments from the model'],
  },
  context: {
    name: 'Customer operational context',
    kind: 'data',
    def: 'on',
    what: 'The customer’s profile, connector status, sync events, application logs, related tickets and release events — read-only and masked.',
    tech: ['PostgreSQL', 'Synthetic seed data'],
  },
  ingest: {
    name: 'Ingestion and chunking',
    kind: 'det',
    def: 'on',
    what: 'Documents are split into structure-aware chunks (450 tokens, 80 overlap) with metadata and SHA-256 content hashes, so re-ingestion doesn’t create duplicates.',
    tech: ['Python ingestion pipeline', 'SHA-256'],
  },
  embed: {
    name: 'Embeddings',
    kind: 'det',
    def: 'on',
    what: 'Each chunk is embedded with BAAI/bge-small-en-v1.5 and stored in pgvector; the 384-dimension size is validated by configuration and the database column.',
    tech: ['BAAI/bge-small-en-v1.5', 'pgvector'],
  },
  filter: {
    name: 'Eligibility filter',
    kind: 'det',
    def: 'on',
    what: 'Removes documents the run may not use — another tenant’s private documents, superseded versions and anything not yet in effect — before ranking, in SQL shared by both rankers.',
    tech: ['Metadata filters in SQL'],
  },
  hybrid: {
    name: 'Dense search + BM25',
    kind: 'det',
    def: 'on',
    what: 'Two independent rankings over the same eligible chunks: vector similarity in pgvector and lexical BM25 (top 12 each).',
    tech: ['pgvector', 'BM25'],
  },
  rrf: {
    name: 'Reciprocal Rank Fusion',
    kind: 'det',
    def: 'on',
    what: 'Merges the dense and BM25 rankings: each chunk scores the sum of 1 / (k + rank) across both lists, with k = 60.',
    tech: ['Deterministic Python'],
  },
  rerank: {
    name: 'Cross-encoder reranking',
    kind: 'det',
    def: 'on',
    what: 'Rescores the fused candidates against the query; the top results (production default 5) become citations. If the cross-encoder is unavailable, retrieval falls back to RRF order and the run records it (retrieval.degraded, score_kind).',
    tech: ['cross-encoder/ms-marco-MiniLM-L-6-v2'],
  },
  citations: {
    name: 'Evidence citations',
    kind: 'det',
    def: 'on',
    what: 'Stable IDs that resolve to stored records or chunks (for example sync_event:<id> or kb:<chunk id>). The UI shows short aliases — E for customer data, K for knowledge. Every claim in a diagnosis points to them.',
  },
  ledger: {
    name: 'Evidence ledger',
    kind: 'det',
    def: 'on',
    what: 'The run’s complete set of allowed evidence: customer items and knowledge citations, each with a stable ID. The Grounding Verifier checks every citation against it.',
  },
  postgres: {
    name: 'PostgreSQL',
    kind: 'infra',
    def: 'on',
    what: 'The system of record: tenants, customers, tickets, events, logs, documents, runs, proposals and audit events.',
    tech: ['PostgreSQL', 'Alembic migrations'],
  },
  pgvector: {
    name: 'pgvector',
    kind: 'infra',
    def: 'on',
    what: 'Stores chunk embeddings for dense retrieval inside the same database.',
    tech: ['pgvector'],
  },
  repos: {
    name: 'Tenant-scoped repositories',
    kind: 'det',
    def: 'on',
    what: 'Every SQL and retrieval query carries a tenant filter derived on the server. Cross-tenant access is covered by isolation tests.',
  },
  history: {
    name: 'Run history',
    kind: 'infra',
    def: 'on',
    what: 'Each analysis is a stored run; re-running creates a new run and earlier runs stay readable (GET /api/v1/tickets/{id}/runs).',
  },
  approvals: {
    name: 'Approval records',
    kind: 'infra',
    def: 'on',
    what: 'Proposals with their status, decision, reviewer, timestamp and idempotency key.',
  },
  audit: {
    name: 'Audit events',
    kind: 'infra',
    def: 'on',
    what: 'An append-only record of verification outcomes, proposals, approvals, rejections, simulated executions and duplicate requests. The database rejects updates and deletes.',
  },
  synthetic: {
    name: 'Synthetic demo data',
    kind: 'data',
    def: 'demo',
    what: 'Two fictional tenants, seeded scenario tickets (expired credential, rate limit, field mapping, insufficient evidence) and a small knowledge corpus (15 documents, 55 chunks). No real customer data.',
  },
  proposal: {
    name: 'Proposed action',
    kind: 'llm',
    def: 'on',
    what: 'Suggested by the Resolution Agent; the server fills in the record IDs and persists it as pending only if verification passed. Only allowlisted actions can be proposed.',
  },
  decision: {
    name: 'Approve or reject',
    kind: 'human',
    def: 'on',
    what: 'The engineer approves or rejects in the UI, with a reason (5–500 characters) and an idempotency key. A rejection executes nothing.',
  },
  recheck: {
    name: 'Server re-check',
    kind: 'det',
    def: 'on',
    what: 'At decision time the server re-checks role (HIGH risk needs support_admin), tenant, run state, verification, the action allowlist, policy against current customer state and the idempotency key — under a row lock.',
    never: ['Rely on UI state alone'],
  },
  simexec: {
    name: 'Simulated execution',
    kind: 'det',
    def: 'demo',
    what: 'Allowlisted simulators only — schedule_sync_retry and create_escalation — as local database effects. A sync retry is refused while the credential is expired. Nothing touches a real CRM.',
    never: ['Perform real remediation', 'Send real messages'],
  },
  idem: {
    name: 'Idempotency',
    kind: 'det',
    def: 'on',
    what: 'One effect per idempotency key. A recorded concurrency test (6 simultaneous approvals with different keys) executed exactly once — mocked provider.',
  },
  auditres: {
    name: 'Audit result',
    kind: 'det',
    def: 'on',
    what: 'The approval and an execution-started event are written before the simulator runs (if they cannot be written, nothing executes); the execution outcome and any duplicate or conflicting request are audited too — all append-only, in the same transaction.',
  },
  scope: {
    name: 'Tenant and customer scope',
    kind: 'det',
    def: 'on',
    what: 'Injected by the server from the resolved identity and the ticket. No model output and no browser value can change it.',
  },
  toolsel: {
    name: 'Read selection',
    kind: 'det',
    def: 'on',
    what: 'By default, which customer data to read is fixed in code. Only when the optional Evidence Agent is enabled does an LLM choose among the six read-only tools.',
  },
  exec: {
    name: 'Validated read-only execution',
    kind: 'det',
    def: 'on',
    what: 'Reads run with schema-checked arguments and server-injected scope. Tool names outside the allowlist are blocked before reaching any data.',
  },
  redact: {
    name: 'Redaction',
    kind: 'det',
    def: 'on',
    what: 'Secrets, token material and configured PII patterns are masked before results enter prompts, logs, traces, audit payloads or the UI.',
  },
  realauth: {
    name: 'Production authentication',
    kind: 'planned',
    def: 'notimpl',
    what: 'There is no OIDC/JWT provider. The identity seam (IdentityProvider) exists, and with DEMO_AUTH_MODE=false every request is refused until a real provider is added.',
  },
  realcrm: {
    name: 'Real CRM integration',
    kind: 'planned',
    def: 'notimpl',
    what: 'No real CRM, email or messaging system is connected. Actions are simulated against the local database.',
  },
  deploy: {
    name: 'Deployment',
    kind: 'planned',
    def: 'notimpl',
    what: 'Nothing is deployed. Hosting settings are documented (docs/08) but not exercised; the system runs locally with Docker Compose.',
  },
};
