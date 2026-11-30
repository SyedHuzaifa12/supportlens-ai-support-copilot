# SupportLens frontend

React + Vite + TypeScript single-page app for the SupportLens FastAPI backend (in [`../backend`](../backend)). It
renders real API data as typed components; the app only calls and claims what the backend contract allows.

Demo boundaries: synthetic data, read-only public visitors, simulated actions only.

## Run locally

```bash
# 1. backend + database (repository root)
docker compose up --build -d
docker compose exec api python -m app.seed            # synthetic data (idempotent)

# 2. frontend (this folder)
cd frontend
npm ci
SUPPORTLENS_API_PROXY_TARGET=http://127.0.0.1:8001 npm run dev   # use your API_HOST_PORT; http://127.0.0.1:5173
```

In development the Vite server proxies `/api`, `/health` and `/ready` to `SUPPORTLENS_API_PROXY_TARGET` (default
`http://127.0.0.1:8000`), so the browser stays same-origin and the backend needs no CORS change. To call an API on
another origin instead, set `VITE_API_BASE_URL` and add this site's exact origin to the backend's `CORS_ALLOW_ORIGINS`.

The run-history screen needs `GET /api/v1/tickets/{id}/runs`, added together with this app. A backend image built
before that change returns 404 for it; rebuild the image (`docker compose up --build -d`).

## Configuration (names only — see `.env.example`)

| Variable                        | Bundled?             | Purpose                                                                                           |
| ------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------- |
| `VITE_API_BASE_URL`             | yes (public)         | API origin; empty = same origin (dev proxy)                                                       |
| `VITE_SUPABASE_URL`             | yes (public)         | Supabase project URL. With the key below it enables the "Launch demo" anonymous sign-in gate      |
| `VITE_SUPABASE_PUBLISHABLE_KEY` | yes (public)         | Supabase **publishable** key only; a secret/service-role key is refused at build time and runtime |
| `VITE_DEMO_USER`                | yes (public)         | Local dev only (ignored when sign-in is configured): `X-Demo-User` selector; not authentication   |
| `SUPPORTLENS_API_PROXY_TARGET`  | no (dev server only) | Where `npm run dev` / `npm run preview` proxy API calls                                           |

Never put a secret in a `VITE_*` variable: it ends up in the public JavaScript. The browser needs no LLM key, database
URL or backend credential.

## Scripts

| Command                                 | What it does                                                                                                                                                                       |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `npm run dev`                           | Dev server on 127.0.0.1:5173                                                                                                                                                       |
| `npm run build`                         | `tsc -b` type-check + production build to `dist/`                                                                                                                                  |
| `npm run preview`                       | Serve `dist/` on 127.0.0.1:4173 (same proxy)                                                                                                                                       |
| `npm test`                              | Vitest: unit + component tests over a mocked HTTP boundary (test-only fixtures)                                                                                                    |
| `npm run lint` / `npm run format:check` | ESLint / Prettier                                                                                                                                                                  |
| `npm run screenshots`                   | Visual check against a running server (`SL_BASE=…`); uses an installed Chrome via `playwright-core`, fails on console errors, page errors, failed API calls or horizontal overflow |

## Layout

```
src/
  app/          router, shell (sidebar, top bar, connection indicator, palette)
  api/          the single HTTP client, one function per route, boundary guards
  components/   icons, badges, overlays (modal/drawer), toasts, flow diagrams
  features/     overview, tickets, investigation, knowledge, audit, architecture, evaluation
  hooks/        query cache, in-flight analyses, preferences, connection
  lib/          formatting, labels for backend enums, evidence ledger, safe text, idempotency keys
  styles/       design system ported from the prototype (+ React additions), fonts
  test/         setup, test-only fixtures and mocked fetch, integration tests
```

Netlify-style static hosting settings are in `netlify.toml` (`npm ci && npm run build`, publish `dist`, SPA fallback).
Nothing in this repository deploys it.

## Also here

- [`legacy_streamlit/`](legacy_streamlit): the archived Day 1 Streamlit placeholder (a readiness page). It is not
  built, deployed or part of any pipeline, and is kept so no earlier work is silently removed.

## Phase 5 — workspaces

Signed-in permanent accounts (email code or Google) can create or join workspaces (`/workspaces`, `/invite#token=…`),
manage members (`/settings`), upload documents (Knowledge), create/import tickets (Tickets), connect Zendesk
(`/integrations`) and see usage (`/usage`). The selected workspace is only a selector sent as `X-Organization`; the
server decides access from memberships on every request. The anonymous demo is unchanged and read-only.
Contracts: `src/types/saas.ts` (mirrors `backend/app/schemas/saas.py`). Tests: `src/test/saas.test.tsx`.
