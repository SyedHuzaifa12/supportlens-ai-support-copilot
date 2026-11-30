# agentic_p2_adaptive_retrieval_heldout_v1: frozen held-out Knowledge Agent evaluation

Data: `agentic_p2_adaptive_retrieval_heldout_v1.json` (machine-readable, per-query rows).
Pre-registration (written **before** the held-out split was read, verified by the run):
`agentic_p2_adaptive_retrieval_heldout_v1_preregistration.json`.
Model: `openai/gpt-oss-20b` (Groq, native). Embedding `BAAI/bge-small-en-v1.5`, cross-encoder `ms-marco-MiniLM-L-6-v2`.
Kind: **live run, one pass per configuration**. Status: **COMPLETED** (not stopped, no HTTP 429).

## Result in one line

On 30 held-out ticket-style queries the weak-retrieval condition **never fired**, so the Knowledge Agent made
**0 rewrite calls and spent 0 Groq tokens**, and its results are **identical** to the baseline. No gain was
observed or is claimable. `KNOWLEDGE_AGENT_ENABLED` stays `false`.

## Configurations (run once each, on the same queries)

| | Baseline | Knowledge Agent |
|---|---|---|
| What | first retrieval pass only | same first pass; if W1 holds (no results from a healthy retrieval) one Groq rewrite and one retry with the first pass's filters |
| W2 / W3 | n/a | **off** (no calibrated threshold; both `None`) |

Retrieval is deterministic, so both share one first-pass computation and differ only where a retry happens.
There was none.

## Sample and results

| | Value (n beside every rate, Wilson 95%) |
|---|---|
| Held-out queries evaluated | 30 of 30 (20 answerable, 10 unanswerable/abstain-type) |
| Weak by assessment (W1) | 0 / 30 (0.0%, 95% CI 0.0 to 11.4%) |
| Retries performed | 0 / 30 (0.0%, 95% CI 0.0 to 11.4%) |
| False-retry rate (retried among first-pass hits) | 0 / 18 (0.0%, 95% CI 0.0 to 17.6%) |
| Hit@5, baseline and agent | 18 / 20 = 90.0% (95% CI 69.9 to 97.2%), both |
| Hit@1 / Hit@3 / Recall@5 / MRR, baseline and agent | 0.45 / 0.80 / 0.90 / 0.625, both |
| Paired Recall@5 difference (agent minus baseline) | mean 0.0, 95% bootstrap interval [0.0, 0.0], n = 20 pairs |
| Queries improved / worse | 0 / 0 |
| Forbidden-source violations | 0 baseline, 0 agent |
| Cross-tenant sources | 0 baseline, 0 agent |

## Tokens, calls and latency (actual)

| | |
|---|---|
| Groq calls made / failed / refused by the budget | 0 / 0 / 0 |
| Input / output / total tokens | 0 / 0 / 0 (budget 8,000, enforced in code) |
| HTTP 429 | none |
| First-pass retrieval latency (30 queries, CPU container, includes a cold model load on the first) | p50 3.0 s, p95 5.1 s |
| Added latency from the retry | not applicable: no retry happened |

## Pre-registered decision (applied by `decide()` to the numbers above)

| Criterion | Met? |
|---|---|
| Paired Recall@5 gain whose interval excludes 0 | no (0.0 [0.0, 0.0]) |
| At least 5 answerable queries retried | **no (0)** |
| Forbidden-source violations == 0 | yes |
| Cross-tenant sources == 0 | yes |
| Run not stopped and within 8,000 tokens | yes (0 tokens) |

**Decision:** `enable_by_default = false`. Reason recorded by the run: only 0 answerable queries were retried
(< 5), so no measurable gain is possible to claim.

## What this does and does not show

- It shows the shipped configuration (W1 only) is **inert on this data**: it adds no cost, no latency and no
  risk, and changes no result. The mechanism's safety was shown separately (golden regression and security
  tests); this run adds that it also stays out of the way on real held-out queries.
- It does **not** show that adaptive retrieval is useless. The first pass missed 2 of 20 answerable held-out
  queries (Hit@5 90%), but both returned *non-empty* results, which W1 cannot see. Only W2/W3 could, and they
  have no calibrated threshold (the dev split had 0 misses). Calibrating a threshold on these held-out misses
  is **not allowed** and was not done.
- It does **not** measure the quality of the model's rewrites: no rewrite was ever requested, so the live
  rewrite path (task `knowledge_rewrite`) has **never been run against the live provider**; it is covered only
  by mocked-provider tests.

## Limitations

- One run per configuration; run-to-run variance is unmeasured (retrieval is deterministic, so for the first
  pass it is zero by construction; the rewrite path was not exercised).
- Small sample (30 queries, 20 answerable): intervals are wide (Hit@5 69.9 to 97.2%).
- The dataset was authored by the same agent that wrote the code under test (not independent); it was frozen
  before any Phase 2 code existed (see `MANIFEST.json`).
- Latency is from a CPU container and is not a production figure.
- The token budget was never approached; the guard (pessimistic pre-call estimate, stop at the first HTTP 429,
  no retries, no repairs) was verified on a mocked provider only.

## Integrity

No frozen dataset, prompt, threshold, scoring rule or historical report was modified after the held-out result
was produced. The run refused to start unless the pre-registered source hashes, dataset hash and thresholds
matched (`preregistration_sha256` is recorded in the JSON).
