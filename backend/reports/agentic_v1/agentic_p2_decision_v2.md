# Phase 2 (Knowledge Agent): feature-flag decision, v2 (supersedes v1)

v1 (`agentic_p2_decision_v1.md`) was written before the held-out evaluation and says it was NOT RUN. It is kept
unchanged as the record of that earlier state. This file records the outcome of P2.4.

## Decision

`KNOWLEDGE_AGENT_ENABLED` **stays `false` by default.** The held-out evaluation did not demonstrate a gain
under the pre-registered rule, and could not have, because the only armed criterion (W1) never fired.
W2 and W3 stay off. Nothing was tuned, re-scored or re-run after the held-out result.

## Evidence

| Source | Finding |
|---|---|
| `agentic_p2_adaptive_retrieval_heldout_v1.json` (held-out, live, one pass) | 30 queries, 0 weak, 0 retries, 0 Groq calls, 0 tokens; baseline == agent: Hit@5 18/20, Recall@5 0.90, MRR 0.625; paired Recall@5 difference 0.0 [0.0, 0.0]; forbidden and cross-tenant violations 0 |
| `agentic_p2_calibration_dev_v1.json` (dev, no LLM) | 0 first-pass misses on 14 answerable dev queries, so no threshold is supportable |
| `agentic_p2_golden_regression_v1.json` (47 queries, scripted rewriter, retry forced) | Hit@5 and MRR unchanged, 0 forbidden, 0 cross-tenant |

## Reading

1. The shipped criterion (W1, no results) is a corner-case guard; on real queries retrieval nearly always
   returns something, so W1 is inert (0 of 20 dev, 0 of 47 golden, 0 of 30 held-out).
2. There is headroom the agent cannot reach: the held-out first pass missed 2 of 20 answerable queries with
   non-empty results. Detecting such cases needs W2 or W3, which need a calibrated threshold, which needs a
   development set that actually contains misses. The current dev split has none.
3. The quality of model-written rewrites remains **unmeasured**: the live rewrite path was never triggered in
   the held-out run.

## What would have to be true to reconsider

A new, versioned, larger development set containing first-pass misses (written without looking at the held-out
queries), a calibration that clears the pre-set limits (`RULES` in `knowledge.py`), and then a **new**
held-out run (`..._v2`) with its own pre-registration and token budget. The existing held-out split has now
been used once and should be treated as spent for tuning purposes.
