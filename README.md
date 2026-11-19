# SupportLens

**Evidence-grounded multi-agent customer support resolution copilot** — an internal tool that
helps support engineers investigate technical tickets by joining tenant-scoped customer
evidence with version-aware product knowledge, then keeping a human in control of any action.

> **Status: Day 1 of 5 complete (foundation).** The database, synthetic data, tenant-scoped
> data access, ticket API, health/readiness probes and Docker stack work and are tested.
> **Not built yet:** document chunking/embeddings and hybrid retrieval (Day 2), the LangGraph
> workflow and LLM agents (Day 3), verification/approval/audit/evaluation (Day 4), the real UI
> (Day 5). Nothing in this repository claims otherwise — see [Status](#status) below.

All data is synthetic. There are no real customer records, credentials or external integrations.

---

## Quick start (Docker Compose)

```bash
cp .env.example .env              # dev-only placeholders; no real secrets
docker compose up --build -d      # postgres + pgvector, API (applies migrations on start), UI
docker compose exec api python -m app.seed     # load synthetic data (idempotent)

# Day 2 - RAG. Models are never downloaded at build or request time; fetch them once:
docker compose exec api python -m app.rag.models prefetch   # ~130 MB into the hf_cache volume
docker compose exec api python -m app.rag.models verify     # loads both models, checks dim + ordering
docker compose exec api python -m app.rag.ingestion         # chunk + embed documents (idempotent)
docker compose exec api python -m app.rag.search "invalid_grant" --tenant tenant_northstar
```

### Day 3 - live ticket analysis (Groq is the only LLM provider)

```bash
# 1. In .env set GROQ_API_KEY=... and LLM_MODEL=<a model id your key can use>, then restart the API:
docker compose up -d api
# 2. LIVE smoke test: lists the models your key can use, checks LLM_MODEL, makes one structured call
docker compose exec api python -m app.agents.smoke
# 3. Analyse a seeded ticket (synchronous, ~15-30 s) and read the run back
curl -s http://127.0.0.1:8001/api/v1/tickets | python -m json.tool | head -20          # pick a ticket id
curl -s -X POST http://127.0.0.1:8001/api/v1/tickets/<ticket-id>/analyse      -H 'content-type: application/json' -d '{"force_refresh": true}'
curl -s http://127.0.0.1:8001/api/v1/runs/<run-id> | python -m json.tool
```

Without a key or model the app still starts and every non-LLM endpoint works; an analysis request
returns `503 LLM_NOT_CONFIGURED`. There is no mocked or canned fallback in the application.

| What | Where |
|---|---|
| API docs (OpenAPI) | http://localhost:8000/docs |
| Liveness / readiness | http://localhost:8000/health · http://localhost:8000/ready |
| UI (Day 1 placeholder) | http://localhost:8501 |
| PostgreSQL (localhost only) | `127.0.0.1:5433` |

Host ports are configurable in `.env` (`API_HOST_PORT`, `UI_HOST_PORT`, `POSTGRES_HOST_PORT`) —
change them if something else on your machine already uses 8000, 8501 or 5433.

The ticket API needs the seed first: demo users live in the database, so before seeding every
request is rejected with `401` (the API fails closed rather than guessing an identity).

```bash
curl "http://localhost:8000/api/v1/tickets?status=open"
docker compose down        # stop (keeps data)      |   docker compose down -v   # also wipe the database
```

## Local development (host Python)

Requires Python 3.11+ (containers use 3.12) and Docker for PostgreSQL.

```bash
docker compose up -d postgres
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements/dev.lock && pip install -e . --no-deps

export DATABASE_URL=postgresql+psycopg://supportlens:supportlens@127.0.0.1:5433/supportlens
alembic upgrade head                 # create/upgrade the schema
python -m app.seed                   # load synthetic data (safe to re-run)
uvicorn app.api.main:create_app --factory --reload --port 8000
```

> Use `127.0.0.1`, not `localhost`, for host-side database URLs: on some systems `localhost`
> resolves to IPv6 first, where the database port is not published, and connections stall.

### Tests and checks

```bash
docker compose up -d postgres        # DB tests create and drop their own throwaway databases
REQUIRE_DB_TESTS=1 pytest            # full suite; without REQUIRE_DB_TESTS, DB tests skip if no DB
pytest -m "not db"                   # unit tests only (no database needed)
RUN_LIVE_GROQ_TESTS=1 LIVE_LLM_MODEL=<model> pytest tests/live   # OPT-IN: real Groq API, spends quota
ruff check app tests && ruff format --check app tests
mypy app
```

Database tests never touch your development database: each session creates a temporary
database, migrates it with Alembic, seeds it, and drops it. Override the server with
`TEST_DATABASE_ADMIN_URL` if your PostgreSQL is not the compose one.

## What exists today

### API (`/api/v1`, plus unversioned probes)

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | Liveness. Never touches the database. |
| GET | `/ready` | Readiness: DB reachable, pgvector installed, migrations at head, `vector(384)` matches config. `503` with per-check detail otherwise; never leaks connection strings. |
| GET | `/api/v1/tickets` | `status`, `limit` (1–200), `offset`. Tenant-scoped, newest first, deterministic paging. |
| GET | `/api/v1/tickets/{ticket_id}` | Ticket + safe customer summary + connector status + last 5 sync events. |
| POST | `/api/v1/tickets/{ticket_id}/analyse` | Body `{"force_refresh": false}` only (a `tenant_id`/`role`/`approved` field is a `422`). Runs the workflow **synchronously** and returns `{run_id, ticket_id, status, reused, error}` with the run's final status. `404` for another tenant's ticket, `409 ANALYSIS_IN_PROGRESS`, `503 LLM_NOT_CONFIGURED`. |
| GET | `/api/v1/runs/{run_id}` | Status, category, diagnosis + hypotheses, customer evidence, knowledge citations with Day 2 scores, resolution draft, escalation, verification, retrieval/LLM diagnostics, errors, timestamps. Another tenant's run is a `404`. |

Errors always look like `{"error": {"code", "message", "request_id", "details?"}}` and every response
carries `X-Request-ID` (a caller-supplied one is honoured only if it is short and benign).

### Demo identity — **not production authentication**

The server, not the client, decides tenant and role. A request may name a demo user with the
`X-Demo-User: <email>` header; that is only a *selector* for a row in `demo_users`, whose tenant and
role are authoritative. Unknown/inactive users get `401`. With no header, the first active agent of
`DEFAULT_DEMO_TENANT_ID` (a tenant **slug**) is used. With `DEMO_AUTH_MODE=false` every request is
rejected (fail closed), and the app refuses to start with demo auth when `APP_ENV=production`.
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
(`data/seed/documents/`, 15 Markdown files with YAML front matter) includes traps for Day 2:
a **superseded** rate-limit runbook (v4.1) beside the current one (v4.2), a **future-dated**
release note (effective 2026-12-01), a lexically similar runbook for a **different integration**
(`slack_notify`), and one tenant-private document per tenant carrying a unique leak marker.

## Architecture (as built)

Modular monolith — `api → services → repositories → models`; no business logic in routes.

```
app/
  api/          FastAPI app factory, routes (thin), dependencies (identity + session)
  core/         config (validated at startup), logging (JSON + redaction), errors, enums, security ctx
  db/           models, Alembic migrations, tenant-scoped repositories, session factory
  schemas/      Pydantic request/response models
  services/     TicketService, ReadinessService, identity (demo) provider, CustomerContextService, AnalysisService
  seed/         validated, idempotent loader for data/seed
  rag/          ingestion, chunking, hybrid retrieval (dense + BM25), RRF, reranker, evidence, citations
  agents/       LangGraph workflow: typed state, nodes, versioned prompts, evidence registry, Groq adapter
  evaluation/   golden-set metrics and report (python -m app.evaluation)
  ui/           Streamlit placeholder (HTTP-only client of the API)
data/seed/      synthetic tenants, users, customers, integrations, events, logs, tickets, documents
data/evaluation/ golden retrieval queries (JSONL)        reports/  generated evaluation reports
docker/         Dockerfiles + entrypoint        requirements/  hash-pinned lockfiles
tests/          unit/ integration/ security/
```

Data model (13 tables, PostgreSQL 16 + pgvector): `tenants` ← `demo_users`, `customers` ←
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
re-checked afterwards. The model has no tools, writes no SQL and never names a tenant or record.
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
| **Day 3** Groq is the only LLM provider; the SDK is created in one adapter (`app/agents/llm.py`) | Nodes never build clients. Tests drive the *real* SDK through an `httpx.MockTransport`, so request building and error mapping are exercised without a fake provider class in the app. |
| Strict JSON-Schema output, validated again by Pydantic; bounded retries and repairs | Strict mode steers generation (enum-restricted evidence IDs, `maxItems`) but is never the validation authority. Transient failures retry up to `LLM_MAX_RETRIES`; malformed output gets `LLM_MAX_REPAIR_ATTEMPTS`; both are bounded by a wall-clock deadline. |
| The model cannot name records: actions are rebuilt with server-supplied IDs | `LLMProposedAction` carries only a reason; `customer_id` / `integration_id` / `ticket_id` / `analysis_run_id` come from trusted context. |
| Policy is code, and corrections are visible | No `schedule_sync_retry` while the credential is expired or a rate-limit cooldown is running; removals are listed in `verification.policy_adjustments`, never silent. |
| Verification **withholds** instead of downgrading silently | If a citation does not resolve (Day 2 `resolve_citations`), the diagnosis is replaced by a `NEEDS_HUMAN_REVIEW` notice and the draft removed. Fuller grounding checks are Day 4. |
| Proposed actions live only in the run's result JSON | No `proposed_actions` rows, approvals, audit events or execution in Day 3. |
| `confirmed_facts` is `[{statement, evidence_ids}]`, not `list[str]` | Makes "a confirmed fact must rest on a customer record" checkable by code. |
| Observability: structlog JSON, redaction by key name | Spec 15. Free-text PII/secret pattern masking is Day 4. |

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
clarification -> reference verification -> persisted run); Groq-only adapter with strict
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

**Day 3 limitations / Day 4 work**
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
- `sentence-transformers`, `rank-bm25` and `numpy` are version-pinned in the Dockerfile but not yet
  in the hash-pinned `requirements/*.lock` (see `requirements/README.md`).
- Tests for the real models are exercised through `app.rag.models verify` and the evaluation, not
  in pytest (the suite uses deterministic fakes and runs without a model download).
- Chunks here are small (mean 49 tokens) because sections are short; the 450/80 setting is
  unexercised for long documents beyond unit tests.
- Exact (sequential) vector search, no HNSW index; correct and fast at this size.
- Historical `as_of` queries cannot resurrect documents whose *status* is now `superseded`.
