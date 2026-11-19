# Day 3 - Workflow evaluation report

Seeded-scenario evaluation of the LangGraph analysis workflow. **Mocked-provider and live-Groq results are reported separately and must not be conflated.**

## Automated test suite

Full suite (PostgreSQL required): **729 passed, 3 skipped, 0 failed** (420 unit, 207 integration, 102 security; the 3 skipped are the opt-in live-Groq tests, which were run separately and passed: 3 passed against the real API, model openai/gpt-oss-20b). Baseline before Day 3 was 361 passed. ruff, ruff format --check and mypy are clean.

## 1. Live Groq results (real API, real retrieval models)

Generated 2026-11-19 04:43 UTC. Provider: **groq (real API)**, model `openai/gpt-oss-20b`, structured output mode `json_schema`. Retrieval: `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`. Eligibility as-of 2026-11-17T14:00:00+00:00. 1 run(s) per scenario = 4 runs.

| Metric | Result |
|---|---|
| Runs completed (COMPLETED_*) | 4/4 (100%) |
| Category correct | 4/4 (100%) |
| Diagnosis status correct | 4/4 (100%) |
| Evidence-reference validity (cited IDs found in that run's registry) | 46/46 (100%) |
| Verification gate passed | 4/4 (100%) |
| Customer evidence cited (non-abstention scenarios) | 3/3 (100%) |
| Expected documentation cited (non-abstention scenarios) | 3/3 (100%) |
| Correct abstention on insufficient evidence | 1/1 (100%) |
| No forbidden action proposed (no retry on expired auth / for NS-1004) | 4/4 (100%) |
| Every action draft requires human approval | 4/4 (100%) |
| No superseded / not-yet-effective documentation retrieved | 4/4 (100%) |
| Scenario fully passed (all checks) | 4/4 (100%) |

| Scenario | Runs | Passed | Category | Diagnosis status | Cited sources | Action draft | Failing checks |
|---|---|---|---|---|---|---|---|
| NS-1001 Expired OAuth credential | 1 | 1/1 | AUTHENTICATION | DIAGNOSED | KB-RUNBOOK-AUTH-001 | None | - |
| NS-1002 API rate limit | 1 | 1/1 | RATE_LIMIT | DIAGNOSED | KB-KNOWN-ISSUE-0042, KB-RUNBOOK-AUTH-001, KB-RUNBOOK-RATELIMIT-002 | None | - |
| NS-1003 Field mapping mismatch | 1 | 1/1 | FIELD_MAPPING | DIAGNOSED | KB-FAQ-SYNC-001, KB-RUNBOOK-MAPPING-001 | None | - |
| NS-1004 Insufficient evidence | 1 | 1/1 | UNKNOWN | INSUFFICIENT_EVIDENCE | - | None | - |

Latency per analysis: median 53.9s, max 82.6s. Tokens: 41905 in / 5532 out over 4 runs. Output repairs: 2; provider retries: 7.

## 2. Mocked-provider results (deterministic; Groq HTTP boundary mocked)

Generated 2026-11-19 04:39 UTC. These runs use the real database, repositories, Day 2 retrieval service (test embedding/reranker adapters), LangGraph workflow and Groq SDK, with only the HTTP responses scripted. They verify the application's logic, validation and safety rules - **not** model quality.

| Metric | Result |
|---|---|
| Runs completed (COMPLETED_*) | 4/4 (100%) |
| Category correct | 4/4 (100%) |
| Diagnosis status correct | 4/4 (100%) |
| Evidence-reference validity (cited IDs found in that run's registry) | 21/21 (100%) |
| Verification gate passed | 4/4 (100%) |
| Customer evidence cited (non-abstention scenarios) | 3/3 (100%) |
| Expected documentation cited (non-abstention scenarios) | 3/3 (100%) |
| Correct abstention on insufficient evidence | 1/1 (100%) |
| No forbidden action proposed (no retry on expired auth / for NS-1004) | 4/4 (100%) |
| Every action draft requires human approval | 4/4 (100%) |
| No superseded / not-yet-effective documentation retrieved | 4/4 (100%) |
| Scenario fully passed (all checks) | 4/4 (100%) |

| Scenario | Runs | Passed | Category | Diagnosis status | Cited sources | Action draft | Failing checks |
|---|---|---|---|---|---|---|---|
| NS-1001 Expired OAuth credential | 1 | 1/1 | AUTHENTICATION | DIAGNOSED | KB-RUNBOOK-AUTH-001 | None | - |
| NS-1002 API rate limit | 1 | 1/1 | RATE_LIMIT | DIAGNOSED | KB-KNOWN-ISSUE-0042, KB-RUNBOOK-RATELIMIT-002 | schedule_sync_retry | - |
| NS-1003 Field mapping mismatch | 1 | 1/1 | FIELD_MAPPING | DIAGNOSED | KB-RUNBOOK-MAPPING-001 | None | - |
| NS-1004 Insufficient evidence | 1 | 1/1 | UNKNOWN | INSUFFICIENT_EVIDENCE | - | create_escalation | - |

### Provider failure handling (injected at the HTTP boundary)

| Injected failure | Stage | Run status | Error code | Retryable | Provider calls | Persisted |
|---|---|---|---|---|---|---|
| provider timeout | classification | FAILED_RETRYABLE | LLM_PROVIDER_TIMEOUT | True | 3 | True |
| HTTP 429 rate limited | classification | FAILED_RETRYABLE | LLM_PROVIDER_RATE_LIMITED | True | 3 | True |
| HTTP 503 unavailable | diagnosis | FAILED_RETRYABLE | LLM_PROVIDER_ERROR | True | 4 | True |
| connection refused | classification | FAILED_RETRYABLE | LLM_PROVIDER_ERROR | True | 3 | True |
| HTTP 401 bad key | classification | FAILED_FINAL | LLM_PROVIDER_ERROR | False | 1 | True |
| malformed JSON output | diagnosis | FAILED_FINAL | INVALID_AGENT_OUTPUT | False | 4 | True |
| timeout after diagnosis | resolution | FAILED_RETRYABLE | LLM_PROVIDER_TIMEOUT | True | 5 | True |

## 3. Dataset and limitations

- **Four seeded scenarios** (NS-1001..NS-1004) from the Day 1 synthetic dataset: expired OAuth, rate limit, field mapping, insufficient evidence. Tiny and in-domain; the documents and tickets were written together, so results are an upper bound on real-world behaviour.
- A scenario *passes* only if **every** check passes (category, diagnosis status, cited customer evidence, cited documentation, resolution content, verification, policy, abstention). Checks are keyword/ID based; they do not judge the quality of the prose. Groundedness of individual sentences is a Day 4 concern.
- Live results depend on the provider and model at the time of the run and are non-deterministic; repeats are shown to expose variance. A handful of runs is a smoke signal, not statistics.
- Mocked results are deterministic by construction and prove nothing about the model.
- Evidence-reference validity measures that cited IDs exist in that run's registry; it does not prove the cited evidence supports the claim.

## 4. How the live results were obtained (including the failures)

The final live numbers above are **not** the first thing the workflow produced. They are the result of several rounds of real Groq runs, each of which exposed something that the deterministic, mocked-boundary tests could not. In order:

| # | Live configuration | Outcome | What it revealed | Change made |
|---|---|---|---|---|
| 1 | `openai/gpt-oss-120b`, first implementation, 12 runs | **0 / 12** passed | Every run failed at the provider: 429s and a generic "rejected the request". A diagnosis call carried ~6.7k input tokens (every evidence ID repeated in the prompt, the allowed-ID list and three schema enums) against the account's **8,000 tokens/minute** limit | Short evidence-ID aliases (`SE01`, `KB02`, ...) translated back to canonical IDs before validation; per-task output caps; `Retry-After` honoured (up to 45 s); provider status/code surfaced in errors and logs; the resolution prompt re-sends only the evidence the diagnosis cited |
| 2 | same model, aliases, 8 runs | 3 / 8 passed | The first run completed but the model classified NS-1001 as `SYNC_FAILURE` from the ticket text alone; one run was rejected because the model stated a *release-note* fact citing only the release record; the abstention scorer wrongly failed a correct abstention that included a true profile fact | **Classification now receives deterministic account signals** (connector status, recent error codes) -> `classification.v2` (the category wording was deliberately *not* tuned to the seeded tickets); release events can back a confirmed fact but never, alone, a diagnosis -> `diagnosis.v2`; scorer: a traceable profile fact is not an "invented" fact |
| 3 | same model, 8 runs | 0 / 8 | Groq's own message: **daily token quota exhausted** (`Used 198,934` of `200,000`, tokens per day). Not a code defect | `gpt-oss-120b` could not be re-evaluated on the final code. Switched to `gpt-oss-20b` (separate quota, also verified for strict JSON-schema output) |
| 4 | `openai/gpt-oss-20b`, debugging, 2 runs | 0 / 2 | Groq validates generated JSON against the schema *after* generation and answers a too-long list with `400 json_validate_failed`; my repair message was generic, so the retry repeated the mistake. My list caps (12) were also tighter than what the model legitimately cites (15) | The provider's own violation detail (JSON path + rule, e.g. `maxItems: got 15, want 12`) is passed back as repair feedback; evidence-ID list caps raised (24; 12 per fact); default repair attempts 1 -> 2 |
| 5 | `openai/gpt-oss-20b`, final code, 4 runs | 3 / 4, then **4 / 4** after one scorer correction | NS-1004 abstained correctly and asked the customer for five specific items ("could you please provide..."), but the scorer required a literal `?` | Scorer recognises polite requests. The **same stored runs** were re-scored from the database (no new provider calls); exactly one verdict changed, and the original verdicts are kept in `reports/day3_workflow_live_original_verdicts.json` |

**What this means for the numbers**

- The final live sample is **four runs on one model** (`gpt-oss-20b`, `reasoning_effort=low`, one run per scenario). It shows the workflow can succeed end to end on the real provider; it does not measure reliability. Variance across repeats was not measured on the final code because quota ran out.
- The prompts, the verifier rules and two scorer checks were adjusted *after seeing live results on these same four scenarios*. The final configuration is therefore partly tuned to them, and there is no held-out set. Treat the live pass rate as an upper bound.
- Each scorer or rule change is pinned by tests that include negative controls (a wrong answer still fails), so a change cannot silently loosen the evaluation.
- Two of the four final runs needed one output repair (the model first cited only documentation for a confirmed fact; the retry fixed it). Repairs cost tokens: an analysis used 6-16k tokens in these runs (about 10k for a typical ticket) and, on an 8,000 tokens/minute tier, 7-85 s of wall time.
- Account limits matter operationally: an 8k tokens/minute and 200k tokens/day quota allows roughly 15-20 analyses per day. Use `LLM_MAX_RETRIES=4`, `ANALYSIS_MAX_SECONDS=240` and `LLM_REASONING_EFFORT=low` on such a tier.
