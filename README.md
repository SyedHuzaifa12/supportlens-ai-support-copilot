<div align="center">

# SupportLens

**An evidence-grounded, multi-agent support copilot that investigates technical tickets, cites its sources, and
never acts without a human.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React_18-TypeScript-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/backend_tests-2%2C703-brightgreen)
![Data](https://img.shields.io/badge/data-100%25_synthetic-lightgrey)

<img src="assets/screenshots/investigation.png" alt="SupportLens investigation view: customer request, AI diagnosis with citations, and the evidence it rests on" width="900">

</div>

<!-- Live demo: add your Netlify URL here once deployed, e.g. **[Live demo →](https://<site>.netlify.app)** -->

---

## The problem

A support engineer gets *"our CRM sync stopped"*. Answering means reading the ticket, the customer's connector state,
recent sync events and logs, and the right version of the right runbook, then deciding what is actually wrong. LLM
copilots speed this up but fail in ways that matter to a business: they **invent facts**, **cite documents that do not
exist**, **leak one customer's data into another's answer**, and **take actions nobody approved**.

SupportLens is built around those failure modes. The model is allowed to *suggest*; the application *verifies*,
*isolates* and *asks*.

## What it does

1. **Understands the ticket**: classifies it and decides what evidence is needed.
2. **Gathers evidence**: reads only that customer's records (connector status, sync events, logs) and runs hybrid
   retrieval over version-aware product documentation.
3. **Diagnoses**: produces a structured answer that separates *confirmed by evidence* from *likely explanation*, with
   citations to numbered evidence items (E1, E2, ...).
4. **Verifies**: a deterministic grounding verifier checks every citation against the run's own evidence. Answers it
   cannot support are **withheld or visibly downgraded**, never shown as verified.
5. **Proposes, never executes**: any follow-up action comes from a closed allowlist and waits for a human decision,
   recorded in an append-only audit trail.

<table>
<tr>
<td width="50%"><img src="assets/screenshots/overview.png" alt="Overview: work waiting on a person and recent analysis runs"></td>
<td width="50%"><img src="assets/screenshots/evaluation.png" alt="Evaluation page: measured results with their limits stated"></td>
</tr>
<tr>
<td align="center"><sub>Queue of runs awaiting human review</sub></td>
<td align="center"><sub>Evaluation results, with caveats shown next to the numbers</sub></td>
</tr>
</table>

## Architecture

```mermaid
flowchart LR
    U[Support engineer<br/>React + Vite + TypeScript] -->|Supabase JWT| API
    subgraph Render
      API[FastAPI API<br/>auth - RBAC - tenancy]
      W[Worker<br/>PostgreSQL job queue]
      DB[(PostgreSQL 16<br/>pgvector)]
      API --> DB
      W --> DB
    end
    API -. enqueue .-> W
    W --> G[LangGraph workflow]
    G --> R[Hybrid RAG<br/>dense + BM25 + rerank]
    G --> C[Tenant-scoped<br/>customer records]
    G --> L[Groq LLM<br/>optional Gemini fallback]
    G --> V[Grounding verifier<br/>+ PII redaction]
    V --> A[Human approval<br/>+ append-only audit]
```

**The analysis workflow** is an explicit LangGraph state machine (no loops, so it terminates by construction):

```text
classify → fetch customer context → retrieve knowledge → diagnose ─┬→ draft resolution ──────┐
                                                                    └→ draft clarification ───┴→ verify → finalize
```

An optional agentic layer (Evidence Agent with bounded tools, adaptive Knowledge Agent, Supervisor, Critic) can be
switched on per deployment. It is **off by default** and was evaluated rather than assumed to help (see
[Evaluation](#evaluation-and-what-it-does-not-prove)).

## Engineering highlights

| Area | What is built |
|---|---|
| **Grounding** | Deterministic verifier: cited IDs must exist in the run's evidence and be re-read per tenant at verification time; superseded, future-dated and expired documents are ineligible; confidence and conflict rules decide *verified / downgraded / withheld*. |
| **Advanced RAG** | Structure-aware chunking, dense (`bge-small-en-v1.5` on pgvector) + BM25, Reciprocal Rank Fusion, cross-encoder rerank, version- and tenant-aware eligibility filtering, pinned model revisions. |
| **Tenant isolation** | Server-resolved identity, tenant-scoped repositories enforced by a static discipline test, composite `(tenant_id, id)` foreign keys, cross-tenant lookups return `404`. |
| **Human in control** | Closed action allowlist, server-built parameters, role required by risk, one effect per action (row lock + DB constraints + idempotency keys), audit written *before* execution. |
| **Safety at the boundary** | One irreversible PII and secret redactor at the LLM, log, trace and audit boundaries. Prompt-injection text in tickets or documents is treated as data. |
| **Auth and RBAC** | Supabase JWT verification via JWKS (ES256/RS256), organizations and memberships, one permission matrix, public visitors are read-only. |
| **Async jobs** | PostgreSQL queue (`FOR UPDATE SKIP LOCKED`), heartbeats, stale-job recovery, retry with backoff, cancellation, progress streamed from run events. |
| **Cost control** | Per-organization quotas, a global daily token budget, an analysis kill switch, a quota-guarded LLM wrapper, provider-reported token accounting only. |
| **Data lifecycle** | Export without secrets, scoped erasure, encrypted integration credentials (AES-GCM keyring), Zendesk OAuth with PKCE and HMAC webhooks. |
| **Operations** | Alembic migrations run once per release, `/health` and `/ready` (DB, pgvector, migration head, queue), pinned-by-hash dependency locks, Render Blueprint and Netlify config in the repo. |

## Evaluation, and what it does not prove

Numbers are reported with their limits, because a copilot that overstates its own quality is the problem this project
exists to avoid. Full reports are committed in [`backend/reports/`](backend/reports).

| Evaluation | Result | Honest caveat |
|---|---|---|
| Retrieval (47 hand-written queries, 15 documents) | hybrid + rerank: **Hit@5 1.00, MRR 0.974**; BM25-only Hit@5 0.974 | Small synthetic corpus written by the same author |
| Safety (32 cases, 98 checks) | **32/32 cases, 98/98 checks**: citation validity, approval enforcement, duplicate-effect prevention, masking, cross-tenant | Provider is **mocked**; cases are not held out. It tests the application's rules, not model behaviour |
| Integrated agentic comparison (180 runs, 5 configurations) | every run completed; **0 tenant leaks, 0 unknown citation IDs, token accounting exact** | Scripted offline provider: demonstrates pipeline correctness, **not** model quality |
| Live model checks | Groq tool calling works; one live Critic on/off comparison was **inconclusive** (rate limited) and is reported as such | The agentic layer therefore stays off by default |

Everything uses **synthetic data**. There are no real customers, credentials or integrations, and every "action" is a
local database simulation.

## Tech stack

**Backend** Python 3.11+, FastAPI, SQLAlchemy 2, Alembic, LangGraph, Groq (primary LLM, optional Gemini fallback),
sentence-transformers, PostgreSQL 16 + pgvector.
**Frontend** React 18, TypeScript, Vite, Vitest, ESLint, Prettier, Supabase JS (auth only).
**Delivery** Docker, Render (API, worker, database), Netlify (static frontend), Supabase Auth.

## Repository layout

```text
SupportLens/
├── backend/                FastAPI + LangGraph + RAG + PostgreSQL            → Render
│   ├── app/                agents/ rag/ safety/ api/ services/ db/ worker/ integrations/ evaluation/
│   ├── tests/              unit, integration, security (2,703 tests)
│   ├── data/               synthetic seed data and evaluation datasets
│   ├── reports/            committed evaluation reports
│   └── Dockerfile  alembic.ini  pyproject.toml  requirements/ (hash-locked)
├── frontend/               React + Vite + TypeScript SPA                      → Netlify
├── assets/screenshots/     images used in this README
├── docker-compose.yml      local PostgreSQL + API
├── render.yaml             Render Blueprint (database, API, worker)
├── DEPLOYMENT.md           step-by-step deployment guide
└── .env.example            configuration template (names and safe placeholders only)
```

## Quick start

Requires Docker. No API key is needed to explore the app; live analysis needs a Groq key.

```bash
cp .env.example .env                                         # placeholders only; never commit .env
docker compose up --build -d                                 # PostgreSQL + pgvector and the API (applies migrations)
docker compose exec api python -m app.seed                   # synthetic tenants, tickets, documents
docker compose exec api python -m app.rag.models prefetch    # one-time embedding/reranker download
docker compose exec api python -m app.rag.ingestion          # chunk + embed the documents

cd frontend && npm ci && npm run dev                         # http://127.0.0.1:5173
```

- API docs: <http://localhost:8000/docs> · probes: `/health`, `/ready`
- Live analysis: set `GROQ_API_KEY` and `LLM_MODEL` in `.env`. Without them everything else works and an analysis
  request returns `503 LLM_NOT_CONFIGURED`.

## Testing

```bash
cd backend
pytest -m "not db"                 # unit and security tests, no database needed
REQUIRE_DB_TESTS=1 pytest          # full suite (database tests create and drop their own throwaway databases)
ruff check app tests && mypy app   # lint and types

cd ../frontend
npm run lint && npm run typecheck && npm test && npm run build
```

Live-provider tests are opt-in (`RUN_LIVE_GROQ_TESTS=1`) and never run by default.

## Deployment

Netlify serves the static frontend; Render runs the API, a background worker and PostgreSQL from
[`render.yaml`](render.yaml); Supabase provides anonymous demo sessions. The public deployment is **read-only for
visitors**, with customer analyses, uploads and third-party integrations switched off. See
[`DEPLOYMENT.md`](DEPLOYMENT.md).

## Security model

| Concern | Enforced server-side, whatever the client or the model says |
|---|---|
| Identity | Verified Supabase token; the organization header is only a selector checked against an active membership |
| Tenant isolation | Scoped repositories, composite foreign keys, `404` on cross-tenant lookups |
| Authorization | One permission matrix; a route registry test fails if an endpoint has no declared permission |
| Secrets | Never in the repository; `.env` is ignored; the browser holds only a publishable key; integration tokens are encrypted at rest |
| Actions | Allowlisted, simulated, human-approved, idempotent, audited |

## Known limitations

- Deterministic grounding proves provenance and rule compliance, **not** that a sentence is semantically entailed by
  its citation; pattern-based masking cannot find every kind of PII.
- Evaluation datasets are small and written by the same author as the rules they test; live-model evidence is limited.
- The Render deployment has no Hugging Face model cache, so live retrieval is unavailable there; the demo relies on
  seeded data and precomputed runs.
- Billing, PDF ingestion and the Zendesk write path are not production-validated (the Zendesk flow is covered by
  mocked tests only).
- There is no row-level security in PostgreSQL; isolation is enforced in the application layer and tested there.

## License

No license has been chosen yet. All rights reserved by the author until one is added.
