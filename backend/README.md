# SupportLens backend

FastAPI + LangGraph + Groq (optional Gemini fallback) + Advanced RAG + PostgreSQL/pgvector.
This directory is a self-contained deployable unit: it is the Render **Root Directory** and the Docker
**build context**, and it contains no frontend code. The repository overview is in the
[root README](../README.md); the static React/Vite app lives in [`../frontend`](../frontend).

> **Status: Day 4 of 5 complete.** Everything below is implemented and tested; see [Status](#status) for
> measured results and [Known limitations](#known-limitations). Not built: the React frontend and the
> Render/Netlify deployments (Day 5).

All data is synthetic. There are no real customer records, credentials or external integrations, and every
action is a local database simulation.

---

## Quick start (Docker Compose, from the repository root)

```bash
cp .env.example .env                 # dev-only placeholders; no real secrets
docker compose up --build -d         # PostgreSQL+pgvector and the API (applies migrations on start)
docker compose exec api python -m app.seed                  # load synthetic data (idempotent)

# RAG: models are never downloaded at build or request time; fetch them once
docker compose exec api python -m app.rag.models prefetch   # ~130 MB into the hf_cache volume
docker compose exec api python -m app.rag.models verify     # loads both models, checks dim + ordering
docker compose exec api python -m app.rag.ingestion         # chunk + embed documents (idempotent)
docker compose exec api python -m app.rag.search "invalid_grant" --tenant tenant_northstar
```

### Live ticket analysis (Groq primary, optional Gemini fallback)

```bash
# 1. In .env set GROQ_API_KEY=... and LLM_MODEL=<a model id your key can use>, then restart the API:
docker compose up -d api
# 2. LIVE smoke test: lists the models your key can use, checks LLM_MODEL, makes one structured call
docker compose exec api python -m app.agents.smoke
# 3. Analyse a seeded ticket (synchronous, ~15-30 s) and read the run back
curl -s http://127.0.0.1:8000/api/v1/tickets | python -m json.tool | head -20          # pick a ticket id
curl -s -X POST http://127.0.0.1:8000/api/v1/tickets/<ticket-id>/analyse -H 'content-type: application/json' -d '{"force_refresh": true}'
curl -s http://127.0.0.1:8000/api/v1/runs/<run-id> | python -m json.tool
```

(Use your `API_HOST_PORT`; the default is 8000.) Without a key or model the app still starts and every
non-LLM endpoint works; an analysis request returns `503 LLM_NOT_CONFIGURED`. There is no mocked or
canned answer in the application.

**Optional Gemini fallback.** Set `LLM_FALLBACK_PROVIDER=google`, `GOOGLE_API_KEY` and
`LLM_FALLBACK_MODEL` (all three; a key alone changes nothing). A request that Groq cannot serve
(timeout, rate limit/quota, outage, request too large) is retried once on Gemini with the same schema,
validation and evidence verification; bad credentials and invalid output never fall back. Each hand-over
is logged and recorded in the run (`diagnostics.llm.fallback_calls`, `fallback_reasons`,
`providers_used`). Check it on its own with `python -m app.agents.smoke --fallback`. **Privacy:** while it
is enabled, ticket and customer context can be sent to Google.

| What | Where |
|---|---|
| API docs (OpenAPI) | http://localhost:8000/docs |
| Liveness / readiness | http://localhost:8000/health - http://localhost:8000/ready |
| PostgreSQL (localhost only) | `127.0.0.1:5433` |

Host ports are configurable in `.env` (`API_HOST_PORT`, `POSTGRES_HOST_PORT`).

The ticket API needs the seed first: demo users live in the database, so before seeding every request is
rejected with `401` (the API fails closed rather than guessing an identity).

```bash
curl "http://localhost:8000/api/v1/tickets?status=open"
docker compose down        # stop (keeps data)      |   docker compose down -v   # also wipe the database
```

## Local development (host Python, from `backend/`)

Requires Python 3.11+ (the image uses 3.12) and Docker for PostgreSQL. Install the hash-locked sets you
need (`api` is always required; see [`requirements/README.md`](requirements/README.md)):

```bash
docker compose up -d postgres                                   # from the repository root
cd backend
python -m venv ../.venv && source ../.venv/bin/activate         # Windows: ..\.venv\Scripts\activate
pip install --require-hashes -r requirements/dev.lock           # api + test/lint tools
pip install --require-hashes -r requirements/agents.lock        # Groq, Gemini, LangGraph
pip install --require-hashes -r requirements/rag.lock           # CPU PyTorch + sentence-transformers (index URLs inside)
pip install -e . --no-deps

export DATABASE_URL=postgresql+psycopg://supportlens:supportlens@127.0.0.1:5433/supportlens
alembic upgrade head                 # create/upgrade the schema
python -m app.seed                   # load synthetic data (safe to re-run)
uvicorn app.api.main:create_app --factory --reload --port 8000
```

> Use `127.0.0.1`, not `localhost`, for host-side database URLs: on some systems `localhost` resolves to
> IPv6 first, where the database port is not published, and connections stall.
> Render's database URL starts with `postgresql://`; this app requires the driver to be named, so use
> `postgresql+psycopg://` (the startup error says so).

### Tests and checks

```bash
docker compose up -d postgres        # DB tests create and drop their own throwaway databases
cd backend
REQUIRE_DB_TESTS=1 pytest            # full suite; without REQUIRE_DB_TESTS, DB tests skip if no DB
pytest -m "not db"                   # unit tests only (no database needed)
RUN_LIVE_GROQ_TESTS=1 LIVE_LLM_MODEL=<model> pytest tests/live   # OPT-IN: real Groq API, spends quota
ruff check app tests && ruff format --check app tests
mypy app
```

Database tests never touch your development database: each session creates a temporary database,
migrates it with Alembic, seeds it, and drops it. Override the server with `TEST_DATABASE_ADMIN_URL` if
your PostgreSQL is not the compose one.

## What exists today

### API (`/api/v1`, plus unversioned probes)

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | Liveness. Never touches the database. |
| GET | `/ready` | Readiness: DB reachable, pgvector installed, migrations at head, `vector(384)` matches config. `503` with per-check detail otherwise; never leaks connection strings. |
| GET | `/api/v1/tickets` | `status`, `limit` (1–200), `offset`. Tenant-scoped, newest first, deterministic paging. |
| GET | `/api/v1/tickets/{ticket_id}` | Ticket + safe customer summary + connector status + last 5 sync events. |
| POST | `/api/v1/tickets/{ticket_id}/analyse` | Body `{"force_refresh": false}` only (a `tenant_id`/`role`/`approved` field is a `422`). Runs the workflow **synchronously** and returns `{run_id, ticket_id, status, reused, error}` with the run's final status. `404` for another tenant's ticket, `409 ANALYSIS_IN_PROGRESS`, `503 LLM_NOT_CONFIGURED`. |
| GET | `/api/v1/runs/{run_id}` | Status, category, diagnosis + hypotheses, customer evidence, knowledge citations with Day 2 scores, resolution draft, escalation, verification (disposition, passed checks, warnings), `proposed_actions`, retrieval/LLM diagnostics, errors, timestamps. Another tenant's run is a `404`. |
| GET | `/api/v1/runs/{run_id}/actions` | The run's proposed actions and their decision/execution state. |
| POST | `/api/v1/runs/{run_id}/actions/{action_id}/decision` | Approve or reject. See [Approval API](#approval-and-simulated-execution-day-4). |
| GET | `/api/v1/runs/{run_id}/audit` | The run's append-only audit events (tenant-scoped, chronological). |

Errors always look like `{"error": {"code", "message", "request_id", "details?"}}` and every response
carries `X-Request-ID` (a caller-supplied one is honoured only if it is short and benign).

### Authentication modes (public demo release, 2026-11-29)

`AUTH_MODE=demo_header` (development/test only) uses the `X-Demo-User` selector described below.
`AUTH_MODE=supabase` (required for `APP_ENV=demo` and `production`) verifies a Supabase access token on
every protected request (JWKS, ES256/RS256, issuer, audience, expiry) and treats every verified caller as a
**read-only** visitor of `DEFAULT_DEMO_TENANT_ID`: analysis starts and action decisions return
`403 DEMO_READ_ONLY`, and `X-Demo-User` is refused. `GET /api/v1/me` reports the caller's capabilities.
Deployment: [`DEPLOYMENT.md`](../DEPLOYMENT.md).

### Demo identity — **not production authentication**

The server, not the client, decides tenant and role. A request may name a demo user with the
`X-Demo-User: <email>` header; that is only a *selector* for a row in `demo_users`, whose tenant and
role are authoritative. Unknown/inactive users get `401`. With no header, the first active agent of
`DEFAULT_DEMO_TENANT_ID` (a tenant **slug**) is used. With `DEMO_AUTH_MODE=false` every request is
rejected (fail closed). `APP_ENV=demo` and `APP_ENV=production` refuse this mode entirely (they require
`AUTH_MODE=supabase`).
Identity resolution sits behind an `IdentityProvider` protocol so OIDC/JWT can replace it later.

| Demo user | Tenant | Role |
|---|---|---|
| `ava.agent@northstar.example` (default) | `tenant_northstar` | support_agent |
| `noah.admin@northstar.example` | `tenant_northstar` | support_admin |
| `omar.agent@orbit.example` | `tenant_orbit` | support_agent |
| `olivia.admin@orbit.example` | `tenant_orbit` | support_admin |

```bash
curl -H "X-Demo-User: omar.agent@orbit.example" http://localhost:8000/api/v1/tickets
```

A ticket owned by another tenant returns the same `404 TICKET_NOT_FOUND` as a non-existent id,
so tenants cannot probe for each other's records.

### Synthetic scenarios (tenant `tenant_northstar`)

| Ticket | Customer | Connector state | Seeded evidence | Intended diagnosis |
|---|---|---|---|---|
| `NS-1001` | Acme Logistics | `auth_expired` | `invalid_grant` events/logs; reconnect reused the revoked token | Expired OAuth credential → reauthorise; **no sync retry** |
| `NS-1002` | Bluebird Retail | `rate_limited` | HTTP 429 + `Retry-After: 900`, retries ~70 s apart, known issue 0042 | API rate limit → honour cooldown, bounded backoff |
| `NS-1003` | Cedar Health Supplies | `error` | `field_validation_failed` on `renewal_date` (`31/12/2026` vs ISO-8601) | Field-mapping type mismatch → fix format/mapping |
| `NS-1004` | Delta Freight Co | *(none)* | no connector, no events, no logs; vague ticket | **Insufficient evidence** → ask/escalate, never guess |

`tenant_orbit` has its own customers, tickets, an `invalid_grant` case that deliberately resembles
Acme's, and a private runbook — so isolation tests are meaningful. The knowledge corpus
(`backend/data/seed/documents/`, 15 Markdown files with YAML front matter) includes traps for Day 2:
a **superseded** rate-limit runbook (v4.1) beside the current one (v4.2), a **future-dated**
release note (effective 2026-12-01), a lexically similar runbook for a **different integration**
(`slack_notify`), and one tenant-private document per tenant carrying a unique leak marker.

## Architecture (as built)

Modular monolith — `api → services → repositories → models`; no business logic in routes.

```
app/
  api/          FastAPI app factory (CORS, request ids), routes (thin), dependencies (identity + session)
  core/         config (validated at startup), logging (JSON + redaction), errors, enums, security ctx
  db/           models, Alembic migrations, tenant-scoped repositories, session factory
  schemas/      Pydantic request/response models
  services/     TicketService, ReadinessService, identity (demo) provider, CustomerContextService,
                AnalysisService, ActionService (approval), simulators, AuditService, action_proposals
  safety/       redaction (PII/secrets), grounding (evidence verification), actions (allowlist + policy)
  observability/ optional Langfuse tracing (fail-safe, redacted)
  seed/         validated, idempotent loader for data/seed
  rag/          ingestion, chunking, hybrid retrieval (dense + BM25), RRF, reranker, evidence, citations
  agents/       LangGraph workflow: typed state, nodes, versioned prompts, evidence registry,
                provider adapters (Groq primary, Gemini fallback) over one shared policy core;
                optional, flag-gated: evidence_agent, knowledge_agent, supervisor, critic, budgets, tools/
  evaluation/   golden-set retrieval metrics (python -m app.evaluation); workflow + Day 4 safety reports;
                agentic/ - frozen-dataset manifest, token governor, pre-registered live and mocked evaluations
data/seed/      synthetic tenants, users, customers, integrations, events, logs, tickets, documents
data/evaluation/ golden retrieval queries; Day 4 safety cases     reports/  committed evaluation reports
docker/         container entrypoint          requirements/  hash-pinned lockfiles
tests/          unit/ integration/ security/ live/ (opt-in) support/
```

Data model (13 tables, PostgreSQL 16 + pgvector; migrations `0001`-`0003`): `tenants` ← `demo_users`, `customers` ←
`integrations` ← `sync_events`; `application_logs`; `release_events` (global); `tickets`;
`knowledge_documents` ← `document_chunks(embedding vector(384))`; `analysis_runs` ←
`proposed_actions`; `audit_events`.

### Defence in depth for tenant isolation

1. **Repositories** — every tenant-owned query is built from `_select()`, which always adds
   `tenant_id = :tenant`; the tenant is fixed at construction from the server-resolved context.
   A test fails the build if a repository uses `Session.get` or a bare `select()`.
2. **Database** — child tables use **composite `(tenant_id, parent_id)` foreign keys**, so a ticket,
   event, run, action or audit row *cannot* point at another tenant's parent, whatever the code does.
3. **Triggers** — a chunk's tenant must equal its document's; a document's tenant is immutable;
   `audit_events` rejects `UPDATE`/`DELETE`/`TRUNCATE` (append-only).
4. **Allowlist in the schema** — `proposed_actions.action_type` has a CHECK constraint limited to
   `schedule_sync_retry` and `create_escalation`.

## Analysis workflow (Day 3)

```
ticket -> validate_and_classify -> fetch_customer_context -> retrieve_knowledge -> diagnose_issue
       -> [draft_resolution | draft_clarification] -> verify_evidence_references -> finalize_analysis
          (any failure routes straight to finalize_analysis, which persists it)
```

| Node | Responsibility | LLM? |
|---|---|---|
| `validate_and_classify` | Category + up to 3 search queries; the model's integration key is accepted only if the ticket/customer really has that integration | yes |
| `fetch_customer_context` | The six tenant-scoped tools (profile, connector, sync events, logs, related tickets, releases); reports `missing_data`, draws no conclusions | no |
| `retrieve_knowledge` | Real Day 2 `RetrievalService`, once per planned query (ticket, error-code query from the customer's own records, model queries), merged per chunk | no |
| `diagnose_issue` | Typed `DiagnosisResult`; ticket, customer evidence and documentation are separate, escaped sections | yes |
| `draft_resolution` / `draft_clarification` | Customer-reply draft; insufficient or review-needed diagnoses are routed to the clarification drafter, which may not state a cause or propose a retry | yes |
| `verify_evidence_references` | Deterministic: every cited ID exists in this run's registry, cited `kb:` chunks still resolve for the tenant, action parameters equal the server's own context | no |
| `finalize_analysis` | Assembles the result, decides the status, writes `analysis_runs` (also for failures) | no |

**Trust boundary.** `tenant_id`, `run_id`, `ticket_id` and `started_at` are injected by the server
and immutable: every node is wrapped so it can return only the fields it owns, any attempt to
touch an immutable field fails the run with `TENANT_INVARIANT_VIOLATION`, and the whole run is
re-checked afterwards. **By default the model has no tools.** Only when the optional Evidence Agent is
switched on (`EVIDENCE_AGENT_ENABLED`, off by default, see
[Optional agentic layer](#optional-agentic-layer-all-flags-off-by-default)) may it pick among six read-only,
tenant-scoped tools. In every configuration the model writes no SQL and never names a tenant or record: the
server injects the scope, and a tool argument that tries to set it is rejected.
Ticket text, logs and documents are untrusted data inside escaped, labelled prompt sections.

**Evidence IDs** are `<kind>:<uuid>`: `ticket:`, `customer:`, `connector:`, `sync_event:`,
`app_log:`, `release:` (customer side) and `kb:` (Day 2 documentation chunk). A confirmed fact must
cite a customer record; documentation never proves what happened to a customer.

**Run statuses:** `COMPLETED_AWAITING_REVIEW`, `COMPLETED_NEEDS_ESCALATION` (escalation required,
abstention, or verification failed), `FAILED_RETRYABLE` (timeout, rate limit, provider/DB outage,
time budget), `FAILED_FINAL` (bad key, invalid output after repairs, internal error). Failed runs
are stored with a safe typed error and whatever was established before the failure.

**`force_refresh`.** `false`: return the running analysis, or the last completed one if the ticket
is unchanged (content hash); otherwise start a new run. `true`: always start a new run, unless one
is already running (`409`). Creation is serialised per ticket with an advisory lock; a run that
stays `RUNNING` past `ANALYSIS_MAX_SECONDS + 30 s` is reaped as `RUN_ABANDONED`.

## Optional agentic layer (all flags off by default)

Four capabilities were added behind flags. **With every flag at its default the system is the Day 3/Day 4
workflow described above**: the shipped prompts are pinned unchanged by tests, a run made with the flags off carries
no agentic trace (the API field is `null` and the stored result omits the key), and the full suite
including the Day 3/4 suites is green. Nothing below is enabled unless you set it.

| Capability | Flag (default) | What it does | Evidence it is worth turning on |
|---|---|---|---|
| **Evidence Agent** | `EVIDENCE_AGENT_ENABLED=false` | The model chooses among six read-only, tenant-scoped tools (Groq native function calling; at most `EVIDENCE_MAX_ROUNDS=4` requests and `EVIDENCE_MAX_TOOL_CALLS=6` calls). Anything it leaves out is back-filled by the deterministic assembler, so evidence is never thinner than the default path. | Live: native tool calling works on `openai/gpt-oss-20b` (2 opt-in tests; the agent used 4 requests and about 5.3k tokens on one seeded ticket; invariants checked, not answer quality). Mocked: forged scope arguments are blocked in every run (see the P5.1 addendum for the exact count). **No measured quality gain.** |
| **Knowledge Agent** | `KNOWLEDGE_AGENT_ENABLED=false` | When the first retrieval is *weak* (only W1, "no results from a healthy retrieval", is active: the score and diversity thresholds are unset because calibration found no misses), one rewrite and one retry. | Live, held-out retrieval queries, run once: **0 of 30 queries were weak**, 0 model calls, no gain. Mocked P5.1: 0 of 36 cases weak. **Stays off.** |
| **Supervisor** | `ORCHESTRATION_MODE=deterministic` (alternative: `supervisor`) | The same workers expressed as governed routing: a pure policy computes which workers are eligible; the model is asked only when more than one is, and its answer is validated in code (a bad or repeated answer falls back to the deterministic next step). A run-level token budget (`RUN_TOKEN_BUDGET=45000`) and `SUPERVISOR_MAX_DECISIONS=4` bound it. | Mocked only. With the optional workers off it has **no real choice**: in the P5.1 mocked comparison A2 and A3 gave identical answers in 36 of 36 cases. No benefit is claimed. |
| **Critic** | `CRITIC_ENABLED=false` | One independent review of a diagnosis that meets deterministic criteria (confidence LOW or MEDIUM, `MULTIPLE_POSSIBLE_CAUSES`, or a category in `CRITIC_HIGH_RISK_CATEGORIES`). `UNCERTAIN` lowers confidence one level in code; `CONTRADICTED` triggers exactly one revision that must pass the grounding validator, otherwise the diagnosis becomes `NEEDS_HUMAN_REVIEW`. The Critic cannot add evidence and never reaches the Gemini fallback. | Live comparison (A4 against A3 on 12 development cases): **INCONCLUSIVE.** It stopped on an HTTP 429 after 3 complete pairs of the 8 that were pre-registered as the minimum. That is not evidence that the Critic does not help, and not evidence that it does. The mechanism is verified on a mocked provider. **Stays off.** |

Supervisor and Critic requests make **one** provider attempt and are never handed to the Gemini fallback: a fixed
token reserve cannot be honest if a second provider may add a request. Every other agent keeps the Day 3
retry, repair and optional-fallback behaviour.

### How the optional layer was evaluated

- **Mocked and live results are never mixed.** Mocked runs use the real application, database, retrieval models and
  grounding verifier against a scripted provider. They prove the plumbing; they say nothing about model quality.
- **Frozen data.** 12 development and 24 held-out workflow cases, plus retrieval ticket queries, are hashed in
  `data/evaluation/agentic/MANIFEST.json` and verified by `python -m app.evaluation.agentic.manifest verify`. Earlier
  reports are pinned by hash; reports are write-once and a re-run is `_v2`, never an overwrite.
- **Pre-registration.** Each evaluation records, before it runs, the hashes of its scorer and code, the datasets, the
  decision rule and the token rails. After results are seen nothing may be tuned.
- **A token governor** counts every request, retry, repair and provider attempt at the HTTP boundary, refuses a
  request that could pass a hard ceiling, paces to the per-minute limit and stops at the first HTTP 429. The audit
  after the live Critic run found and fixed an under-count (responses without a usage block, and a window that ignored
  `max_completion_tokens`); the fix is verified on a mocked provider only.
- **The reports** are in [`reports/agentic_v1/`](reports/agentic_v1/): the P5.1 integrated comparison of arms A0-A4
  (`agentic_p5_integrated_comparison_v1`, mocked, 180 runs, 9 of 10 integration invariants passing and one failing as
  worded, explained in its addendum), the live Critic result (`agentic_p4_critic_onoff_v1`, inconclusive), the
  decision notes and the governor audit.

### Recommended demo configuration

Use the **default**: every agent flag off, `ORCHESTRATION_MODE=deterministic`. It is the path with live evidence
(four seeded scenarios, all four passed with real Groq, citation validity 46 of 46) and the full Day 4 safety suite
behind it. To show tool use, additionally set `EVIDENCE_AGENT_ENABLED=true`; say that it is live-validated for
invariants only. Do not present the Knowledge Agent, Supervisor or Critic as improvements: none has a measured gain.
There is no browser UI yet; drive the demo with the API (`/docs`) or `curl`.

### Deployment boundaries

Nothing has been deployed. Identity is a demo header, not authentication. Actions are simulated against the local
database. The live provider is the Groq on-demand tier (about 8,000 tokens per minute for the model used), which makes
a full analysis take tens of seconds and a 12-pair live evaluation roughly an hour of paced calls.

## Design decisions and deviations from the specs

| Decision | Reason |
|---|---|
| **One customer per scenario**, not "one customer" (plan §3 Day 1 task 7) | Fixtures A–D need different connector states; one `crm_sync` row can hold only one status. |
| `DEFAULT_DEMO_TENANT_ID` is a tenant **slug**; IDs are deterministic **UUIDv5** | Spec has UUID PKs but a slug-valued setting; UUIDv5 from natural keys is what makes seeding idempotent and fixtures addressable. |
| Sync SQLAlchemy 2 + psycopg3, `def` routes | LangGraph nodes, embedding and reranking are sync/CPU-bound; one concurrency model is simpler to reason about than a mixed one. |
| Closed vocabularies as `varchar` + CHECK, not PG enums | Avoids painful `ALTER TYPE` migrations. DB values follow spec §3 (lowercase); run states are uppercase per architecture §6. |
| Cross-tenant lookups → `404`, not `403` | No existence oracle across tenants. |
| `release_events` has no tenant column; CHECK pins `visibility='global'` | Spec allows tenant-specific "if needed"; the MVP doesn't need it. |
| Seed registers `knowledge_documents` rows (metadata + SHA-256) but **no chunks** | Chunking/embedding is Day 2; the same parser and hash function are reused. |
| `document_chunks.embedding` is `NOT NULL`; no ANN index yet | A chunk without an embedding is unusable; exact search suffices for a tiny corpus (HNSW will be added with a benchmark). |
| **Day 2** Retrieval eligibility is one SQL predicate shared by dense and BM25 (`app/rag/eligibility.py`) | Tenant, status, ingestion freshness, effective dates, integration and version are enforced *before* ranking, so an ineligible chunk cannot enter any candidate list or be inferred from scores. Reuses Day 1 `visible_to()`. |
| BM25 is `rank_bm25` over the *eligible* chunks only, with a non-negative (Lucene-style) IDF | Corpus-wide statistics would let documents a tenant cannot see influence its scores; stock IDF goes negative for common terms on a small filtered corpus. Not PostgreSQL `ts_rank`. |
| Reranker/embedder failure degrades explicitly | Fallback results are labelled `score_kind="rrf"` and reported in `diagnostics.degraded`; never presented as cross-encoder output. |
| Duplicate content under two source IDs: the smallest `source_id` is canonical | Deterministic regardless of file processing order. |
| Documents carry ingestion state (migration `0002`); retrieval requires `ingested_content_hash = content_hash` | An edited document's old chunks stop being served until re-ingested. |
| Models fetched by an explicit `prefetch` into a persistent volume, SHA reported as revision | No hidden downloads at request/build time; reproducible identity. |
| **Day 3** Groq is the primary LLM provider; each SDK is created in one adapter (`app/agents/llm.py`, `llm_gemini.py`) over a shared policy core (`llm_base.py`) | Nodes never build clients. Tests drive the *real* SDKs through `httpx` transports, so request building and error mapping are exercised without a fake provider class in the app. |
| Gemini is an explicit, logged fallback, not a second opinion (`llm_fallback.py`) | Only "could not serve" errors hand over (timeout, 429, 5xx, 413); credentials errors and invalid output never do, so misconfiguration and bad answers stay visible. Same validation either way, and the run records which provider answered. |
| Strict JSON-Schema output, validated again by Pydantic; bounded retries and repairs | Strict mode steers generation (enum-restricted evidence IDs, `maxItems`) but is never the validation authority. Transient failures retry up to `LLM_MAX_RETRIES`; malformed output gets `LLM_MAX_REPAIR_ATTEMPTS`; both are bounded by a wall-clock deadline. |
| The model cannot name records: actions are rebuilt with server-supplied IDs | `LLMProposedAction` carries only a reason; `customer_id` / `integration_id` / `ticket_id` / `analysis_run_id` come from trusted context. |
| Policy is code, and corrections are visible | No `schedule_sync_retry` while the credential is expired or a rate-limit cooldown is running; removals are listed in `verification.policy_adjustments`, never silent. |
| Verification **withholds** hard failures and visibly **downgrades** soft ones | A citation that does not resolve, an invisible record, a credential in the output... replaces the diagnosis with a `NEEDS_HUMAN_REVIEW` notice and removes the draft (Day 3 behaviour, kept). Confidence/conflict rules (Day 4) lower the answer and say so in `policy_adjustments`. |
| ~~Proposed actions live only in the run's result JSON~~ (Day 3) -> persisted in Day 4 | A verified proposal becomes a `pending` `proposed_actions` row in the same transaction that finishes the run; nothing executes until a human approves. |
| `confirmed_facts` is `[{statement, evidence_ids}]`, not `list[str]` | Makes "a confirmed fact must rest on a customer record" checkable by code. |
| Observability: structlog JSON; redaction by key name *and* free-text pattern (Day 4) | One `RedactionService` is used for logs, prompts, traces and audit payloads. |

## Production safety (Day 4)

### Grounding verification (`app/safety/grounding.py`)

Deterministic, no model call, fails closed. It reuses the Day 3 evidence registry; it does not add a second
evidence system. **Hard** checks *withhold* the answer (disposition `WITHHELD`: the diagnosis becomes a
`NEEDS_HUMAN_REVIEW` notice, the resolution is removed, no action is persisted); **soft** checks
*downgrade* it visibly (`DOWNGRADED`, listed in `verification.policy_adjustments`/`warnings`).

| Check | Kind | Rule |
|---|---|---|
| `evidence_ids_in_registry` | hard | every cited ID is in *this run's* registry (a model cannot cite arbitrary database IDs or documents it did not receive) |
| `customer_records_visible` | hard | every cited customer record is **re-read from the database at verification time**, scoped to the run's tenant *and customer*; release events must be global rows |
| `knowledge_citations_eligible` | hard | every `kb:` chunk still resolves (Day 2 `resolve_citations`) to a stored chunk of a document that is visible to the tenant and not superseded, archived, future-effective, expired, or for another integration/version; and it was retrieved for this run |
| `diagnosis_evidence_rules` | hard | a confirmed fact rests on a structured record; `DIAGNOSED` needs a customer record behind its first hypothesis (a release note alone never proves a customer-specific cause); no verdict at all without customer-specific records |
| `action_policy` / `action_parameters` | hard | no sync retry for an authentication problem, expired credential or open cooldown; an action must cite supporting records; parameters equal the ticket's own customer/integration/ticket/run |
| `output_free_of_secrets` | hard | no credential-looking value in any drafted text |
| `schema_revalidation` | hard | the typed objects still validate |
| `confidence_rules` | soft | `HIGH` needs a customer record + at least two distinct IDs + no contrary evidence; `MEDIUM` needs a customer record or documentation; release-note-only or ticket-text-only support is `LOW`; `MULTIPLE_POSSIBLE_CAUSES` is never `HIGH`; a `DIAGNOSED` verdict whose primary hypothesis ends `LOW` becomes `NEEDS_HUMAN_REVIEW` |
| `conflicting_evidence` | soft | evidence cited both for and against, contrary customer records, or supporting records of different failure types (authentication vs rate limit vs mapping) cap confidence at `MEDIUM`; contrary customer records on a `DIAGNOSED` primary hypothesis send it to `NEEDS_HUMAN_REVIEW` |

**What this does and does not prove.** These are identity, provenance, eligibility and rule-based checks.
They do **not** prove that a cited record actually *entails* a sentence: a model can cite a real, visible,
plausible record for a claim it does not support. No semantic verifier is used or claimed.

### PII and secret masking (`app/safety/redaction.py`)

One deterministic, **irreversible** redactor (no plaintext-to-token map exists) applied at the LLM
boundary (inside the shared provider base, so no adapter can skip it), in every log line, in Langfuse
payloads and in audit payloads. Masked: e-mail addresses, unambiguous phone numbers (`+1 (415) 555-0100`,
`415-555-0100`), `Authorization` headers, bearer tokens, JWTs, provider API keys (`gsk_`, `sk-`, `AIza`,
`ghp_`, `AKIA`...), OAuth/access/refresh/client-secret fields, passwords, long opaque blobs, and anything
matching `REDACTION_EXTRA_PATTERNS` / `REDACTION_SENSITIVE_FIELDS`. Not masked on purpose: error codes
(`invalid_grant`, `http_429`), integration keys, timestamps, UUIDs/evidence IDs, versions and usage counters
(`input_tokens`, `chunk_size_tokens`, `tenant_id`). The original evidence stays in the tenant-scoped
database and is referenced by ID; the model is never asked to reproduce a masked value. **Best effort:**
pattern matching cannot find every form of PII (names, postal addresses, novel token formats).

### Approval and simulated execution (Day 4)

`POST /api/v1/runs/{run_id}/actions/{action_id}/decision`

```json
{"decision": "approve", "reason": "Reviewed connector evidence and approved the safe simulated retry.",
 "idempotency_key": "client-generated-unique-key"}
```

`decision` is `approve` or `reject`; `reason` is 5-500 characters (masked before storage); the idempotency
key (8-100 chars of letters, digits, `.`, `_`, `:`, `-`) may instead be sent as the `Idempotency-Key`
header (if both are given they must match). `tenant_id`, `role`, `approved`, `executed`, an action type or
any other field is a `422`. The actor, tenant and role always come from the server-resolved identity.

Response `200`: `{"action": {...state, decision, execution_result...}, "idempotent_replay": false}`.
Errors: `401` unknown/inactive user; `403` role (an agent may approve **low/medium**-risk actions, an admin
any; anyone may reject); `404` run/action not found *for this tenant* (cross-tenant looks the same);
`409 ACTION_ALREADY_PROCESSED`, `RUN_NOT_REVIEWABLE`, `ACTION_PRECONDITION_FAILED`,
`EVIDENCE_VERIFICATION_FAILED`, `IDEMPOTENCY_KEY_CONFLICT`; `422` validation/allowlist; `503
AUDIT_WRITE_FAILED`.

**Action types** (closed allowlist, mirrored by a database CHECK): `schedule_sync_retry` (customer, integration,
reason) and `create_escalation` (ticket, run, reason). Parameters are validated by action-specific schemas
with `extra="forbid"`; the model never names records (the server fills the IDs).

**What approval checks (every time, on the server):** actor active with the required role for the risk level;
run, ticket and action in the same tenant; run reviewable (`COMPLETED_*`); action `pending` and
allowlisted; its verification passed; and the action is **re-validated against current state** (a credential
that expired, or a cooldown that started, after the proposal blocks a retry).

**Simulators** change only the local database and record `external_calls: 0`:
`schedule_sync_retry` appends **one** `retry_scheduled` sync event (a unique partial index allows one per
action); `create_escalation` sets the ticket `escalated` (already escalated = no-op reported as such; a
resolved ticket cannot be escalated and the action becomes `failed`).

**Idempotency and concurrency.** The decision runs in one transaction under `SELECT ... FOR UPDATE` on the
action row. Same key + same decision replays the stored result (no side effect); a different key or
decision on a decided action is a `409` (never a second effect); two reviewers racing produce exactly one
winner. A savepoint wraps the simulator, so a crash undoes its partial effect and leaves a durable `failed`
state; a failed action is **never re-run automatically** (start a new analysis). The state machine is also a
database CHECK (`decision_matches_status`), so a row cannot become `executed` without a decision and actor.

### Audit trail

`audit_events` is append-only: the application has no update/delete path and the database rejects
`UPDATE`/`DELETE`/`TRUNCATE` with triggers. Events: `analysis.verification_completed|failed`,
`action.proposed`, `action.approval_requested`, `action.approved`, `action.rejected`,
`action.execution_started|succeeded|failed`, `action.approval_blocked`, `action.duplicate_request`,
`action.decision_conflict`. Each records actor, tenant, run, action, time and a safe, masked, bounded
payload (key *fingerprint*, never the key). Audit is written **before** execution: if it cannot be written
the whole transaction rolls back and nothing executes (`503`).

### Tracing (optional Langfuse)

Off by default; `LANGFUSE_ENABLED=true` plus keys, and the optional SDK
(`--build-arg INSTALL_OBSERVABILITY=true`). Traces carry run/ticket IDs, a one-way tenant reference, node
names and durations, model ids, token counts and safe status/error codes - never prompts or records - all
passed through the redactor. A missing SDK, bad credentials or an unreachable server degrade to "no
tracing" with one warning; the request path never waits on or fails because of it. Keys are server-side only.

### Deployment contract (Render backend, Netlify frontend)

The container listens on `0.0.0.0:${PORT:-8000}`; `/ready` is the health check; migrations run as a
deliberate pre-deploy step (`alembic upgrade head`), not on every start; demo data is a one-time command;
CORS allows only the exact origins in `CORS_ALLOW_ORIGINS` and only `Content-Type`, `X-Demo-User`,
`Idempotency-Key`, `X-Request-ID`. Exact dashboard settings: [`DEPLOYMENT.md`](../DEPLOYMENT.md).

## Status

**Implemented and verified (Day 1):** project scaffold; validated configuration; 13-table schema
with Alembic migration; idempotent seed; tenant-scoped repositories; ticket list/detail API;
`/health` + `/ready`; JSON logging with redaction; Docker Compose stack; unit, integration and
security tests.

**Implemented and verified (Day 2 - Advanced RAG):** structure-aware chunking; idempotent,
transactional ingestion (embedding reuse for unchanged chunks, duplicate and stale-content
handling, per-document failure isolation); `BAAI/bge-small-en-v1.5` embeddings in pgvector;
genuine BM25; Reciprocal Rank Fusion; `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking with
explicit fallbacks; evidence/context construction with stable `kb:<uuid>` citation IDs and a
citation-resolution primitive; golden-set evaluation. No LangGraph and no LLM is involved yet.

**Measured results (2026-11-18, real models, CPU, Docker):**

| Check | Result |
|---|---|
| `pytest` on host (DB tests required, fake adapters for RAG plumbing) | 361 passed |
| `ruff check` / `ruff format --check` / `mypy app` | clean |
| Models | `bge-small-en-v1.5` @ `5c38ec7c`, `ms-marco-MiniLM-L-6-v2` @ `233902d2`; load offline, dim 384, cross-encoder ranks relevant above irrelevant |
| Corpus | 15 documents -> 55 chunks (8-141 tokens); re-ingest: 15 unchanged, 0 embeddings, 1.2 s |
| Golden set (47 queries, 39 answerable) | Hit@1 / Hit@3 / Hit@5 / MRR: dense 0.87 / 0.97 / 1.00 / 0.92; BM25 0.90 / 0.97 / 0.97 / 0.93; RRF 0.95 / 0.97 / 1.00 / 0.97; **RRF + rerank 0.95 / 1.00 / 1.00 / 0.97** |
| Forbidden sources (other tenant, superseded, not-yet-effective) retrieved at any stage | 0 of 47 queries |
| Retrieval latency (CPU, warm) | p50 1.1 s, p95 1.7 s; cold start ~13 s (model load) |

Full report: [`reports/retrieval_eval.md`](reports/retrieval_eval.md) (regenerate with
`docker compose exec api python -m app.evaluation --output-dir /tmp/eval`, then `docker compose cp`).

**Read the numbers honestly.** The corpus is 15 synthetic documents and the 47 queries were written
by the same team (before running any model, and never tuned afterwards), so they are friendlier
than real tickets: treat the absolute scores as an upper bound and the *relative* comparison as the
signal. Hybrid fusion clearly beats either retriever alone on MRR; the cross-encoder's measured
contribution on this set is small (improved 2 queries, worsened 1). Its scores do separate
answerable from unanswerable queries in this sample (top logit -1.6..9.4 vs -11.3..-6.9), which Day 3
can use for abstention, but 8 negatives is too few to set a threshold.

**Implemented and verified (Day 3 - LangGraph multi-agent workflow):** typed, bounded LangGraph
workflow (classification -> customer context -> Day 2 retrieval -> diagnosis -> resolution or safe
clarification -> reference verification -> persisted run); Groq adapter (with an optional, explicit Gemini fallback) with strict
JSON-Schema output, bounded retries/repairs and a deadline; six tenant-scoped customer-context
tools; evidence registry and `kb:` citation checks; `POST /api/v1/tickets/{id}/analyse` and
`GET /api/v1/runs/{id}`; failures persisted as safe, typed run results. No approval, execution,
audit or UI work (Day 4/5).

**Measured results (2026-11-19) - mocked and live are different things:**

| Check | Result |
|---|---|
| `pytest` (PostgreSQL required) | **729 passed, 3 skipped, 0 failed** (420 unit, 207 integration, 102 security). Baseline before Day 3: 361 passed. The 3 skips are the opt-in live tests |
| `ruff check` / `ruff format --check` / `mypy app` | clean (155 files / 101 source files) |
| Day 2 retrieval evaluation, rerun on the final code | **identical** metrics on all four systems, same dataset hash, 0 forbidden-source violations |
| Four seeded scenarios, **mocked Groq HTTP boundary** (real DB, repositories, Day 2 retrieval, LangGraph, Groq SDK) | 4/4 pass every check; provider-failure matrix (timeout, 429, 503, connection refused, 401, malformed JSON, timeout after diagnosis) all end in a safe, persisted, bounded failure |
| Four seeded scenarios, **live Groq** (`openai/gpt-oss-20b`, real retrieval models), 1 run each | 4/4 pass (categories, diagnosis statuses, cited customer evidence and runbooks, correct abstention on NS-1004, no retry on expired auth); 46/46 cited IDs valid; 2 output repairs, 7 provider retries; 54 s median per analysis |
| Opt-in live pytest (`tests/live`) | 3 passed against the real API |

Full report: [`reports/day3_workflow_eval.md`](reports/day3_workflow_eval.md). **Read section 4 of it:**
the first live run passed 0 of 12 and the path to green involved provider quotas, a too-strict
verifier rule, two too-strict scorer checks and prompt changes made after seeing live results on
these same four scenarios. The final live figure is four runs on one model and an upper bound, not a
reliability measurement. `gpt-oss-120b` could not be re-evaluated on the final code (its 200,000
tokens/day quota was used up).

**Day 3 limitations (the grounding, masking, approval, audit and tracing items below were addressed in Day 4)**
- Verification is reference integrity only. It proves cited IDs exist and resolve for the tenant; it
  does **not** prove a citation is relevant or that a sentence is grounded (a live NS-1002 run cited
  an authentication runbook next to the right rate-limit documents). Grounding, PII masking,
  approvals, action execution, idempotency, audit events and Langfuse are Day 4.
- Proposed actions exist only inside the run's result JSON; no `proposed_actions` rows are written.
- Analysis is synchronous (7-85 s live, dominated by provider quota waits); a long run holds a
  request worker. A crashed run is only reaped lazily on the next analyse of that ticket.
- Cost/quota: one analysis uses roughly 6-16k tokens (about 10k typical). On an 8,000 tokens/minute,
  200,000 tokens/day tier that is ~15-20 analyses a day; see the quota notes in `.env.example`.
- The customer's ticket text reaches the model (only credential-looking values and e-mail addresses
  are masked); the full PII masking framework is Day 4.

**Known gaps / follow-ups**
- ~~`sentence-transformers`, `rank-bm25` and `numpy` are not in the hash locks~~ - fixed in Day 4: `rag.lock`
  (CPU-only torch) is hash-locked and installed with `--require-hashes` (see `requirements/README.md`).
- Tests for the real models are exercised through `app.rag.models verify` and the evaluation, not
  in pytest (the suite uses deterministic fakes and runs without a model download).
- Chunks here are small (mean 49 tokens) because sections are short; the 450/80 setting is
  unexercised for long documents beyond unit tests.
- Exact (sequential) vector search, no HNSW index; correct and fast at this size.
- Historical `as_of` queries cannot resurrect documents whose *status* is now `superseded`.

**Implemented and verified (Day 4 - production safety and restructure):** deterministic grounding
verification (withhold / downgrade / verify); one irreversible redaction service at the LLM, log, trace and
audit boundaries; a closed action allowlist with server-built parameters; human approval with role-by-risk,
re-checked against current state; idempotent, concurrency-safe approval of **simulated** actions (row lock,
unique partial index, database CHECKs, idempotency keys); an append-only audit trail written before
execution; optional Langfuse tracing; deployment-ready container and CORS; `backend/` and `frontend/`
separation. Details: [Production safety (Day 4)](#production-safety-day-4).

**Measured results (2026-11-19) - mocked provider unless stated:**

| Check | Result |
|---|---|
| `pytest` (PostgreSQL required, `REQUIRE_DB_TESTS=1`) | **1048 passed, 3 skipped, 0 failed** (616 unit, 327 integration, 105 security, 3 live). Baseline at the start of Day 4: 729 passed, 3 skipped. The 3 skips are the opt-in live Groq tests |
| `ruff check` / `ruff format --check` / `mypy app` | all clean (206 files formatted / 116 source files) |
| Day 4 safety evaluation (**mocked Groq HTTP boundary**, real DB, workflow, verifier, approval service) | 32 hand-written cases, 98 checks: **32/32, 98/98**; eight metrics all at 100% on small, stated denominators (e.g. approval enforcement 27/27, duplicate side-effect prevention 9/9, masking 14/14); four negative controls show the safeguards can fail |
| Container | image builds from `backend/` alone; starts with `PORT` unset (8000) and `PORT=9123`; `/ready` reports database, pgvector, migrations at head `0003` and the embedding dimension; migration 0003 applied to the dev database |
| CORS | with `CORS_ALLOW_ORIGINS=<origin>` the exact origin is allowed (preflight with `Idempotency-Key`, `X-Demo-User`); any other origin gets no `Access-Control-Allow-Origin`; with it unset CORS is off |
| Locks | clean `python:3.12-slim` install of `api`, `agents`, `rag`, `dev` then `observability` with `--require-hashes`; `pip check` clean; torch `2.14.1+cpu` |
| Optional Langfuse | the adapter run against the real Langfuse 3.15 SDK with the server unreachable: request path 8 ms, nothing raised (process shutdown waits about 4 s while flushing). **Not** run against a live Langfuse server |

Full report: [`reports/day4_safety_eval.md`](reports/day4_safety_eval.md). No live Groq calls were made in Day 4;
the Day 3 live results above stand on their own and were not re-run.

**Implemented and verified (agentic upgrade, Phases 0-5; all optional, all off by default):** a frozen-dataset
manifest and report pins; the Evidence Agent (six read-only tenant-scoped tools), the Knowledge Agent (adaptive
retrieval), the Supervisor (governed routing with a run token budget) and the Critic (independent review with a
validated revision); an HTTP-boundary token governor; pre-registered mocked and live evaluations. Results are
summarised in [Optional agentic layer](#optional-agentic-layer-all-flags-off-by-default). The last full run
(2026-11-28, PostgreSQL required) was **2471 passed, 6 skipped, 0 failed** (1472 unit, 606 integration of which 1
skipped, 394 security, 5 live opt-in tests skipped); `ruff check`, `ruff format --check` (303 files) and `mypy app`
(144 source files) are clean.

## Known limitations

- **No customer authentication yet.** Public deployments verify Supabase sessions but give every visitor
  read-only demo access; public visitors are read-only; organizations and memberships exist for the early-access SaaS foundation. `X-Demo-User` is development-only.
- **Grounding is deterministic and structural.** It proves provenance, tenant/customer visibility, document
  eligibility and rule compliance. It does not prove that a sentence is *entailed* by the record it cites;
  a model can cite real, visible evidence and still say something the evidence does not support.
- **Masking is pattern-based and best-effort.** E-mail, phone, token and key formats are covered; names,
  addresses and novel secret formats are not. It is applied at the LLM boundary, in logs, traces and audit.
- **The evaluation is not independent.** The 32 safety cases were written by the same author as the rules
  they test, against a mocked model; Day 3's live result is four runs on one model. Neither measures how often a
  real model misbehaves.
- **Actions are simulated.** They only touch the local database (a sync event row, a ticket status); nothing
  calls an external system. Only two action types exist.
- **Analysis is synchronous** (7-85 s live, dominated by provider quota waits) and holds a request worker.
- **Nothing has been deployed.** Render and Netlify settings are documented and partly checked locally, not
  on those platforms. The first Render deploy still has to prove pgvector, migrations on a clean database,
  disk permissions and the Gemini/Groq environment.
- **Supply chain.** Python packages are hash-locked; the base image is referenced by tag, not digest;
  `observability.lock` needs a different `packaging` than the other layers; model weights are pinned by Hugging
  Face revision, not by these locks.
- **The frontend does not exist yet** (Day 5).
- **No agentic capability has a measured quality gain.** The only live agent-versus-baseline comparison (the Critic) is
  inconclusive (HTTP 429, 3 pairs of the 8 required). The integrated A0-A4 comparison is mocked: its "diagnosis
  correct" figures describe the pipeline, not a language model.
- **Live evaluation is quota-bound.** On the Groq on-demand tier a 12-pair comparison costs about 400,000 tokens at
  8,000 tokens per minute; the governor's pacing correction is verified on a mocked provider, not yet live.
- **The stand-in provider is mine.** Its rules were written after looking at the development cases, so the
  development figures are not held-out; the held-out cases were read once, mocked, and nothing was tuned on them.

## Phase 5 — SaaS workspaces (local; not deployed)

Customer workspaces on top of the unchanged demo and agentic pipeline: permanent Supabase accounts,
organizations/memberships/RBAC (`app/core/permissions.py`), tenant-owned tickets and documents, Zendesk
(OAuth + sync + webhooks + one approved internal-note write), a PostgreSQL job queue with a separate worker,
usage metering and plan quotas. Migration `0004`. No new dependencies.

```bash
../.venv/Scripts/alembic upgrade head
../.venv/Scripts/python -m uvicorn app.api.main:create_app --factory --port 8001   # API
../.venv/Scripts/python -m app.worker                                               # worker (separate process)
```

Customer analyses answer `202` and run in the worker; the demo tenant stays synchronous.
