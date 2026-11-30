# Phase 2 (Knowledge Agent): feature-flag decision, v1

Date: 2026-11-28. Scope: docs/09 section 7 and P2.1–P2.4. Owner-visible record of what was measured, what was
not, and what the default is.

## Decision

`KNOWLEDGE_AGENT_ENABLED` **stays `false` by default** and the feature stays **opt-in**. W2 and W3 stay
**off** (their settings are `None`). Only W1 (no results from a retrieval that did not fail) is armed when the
flag is turned on.

## Why

| Question | Evidence | Reading |
|---|---|---|
| Is there headroom for a retry to help on development ticket-style queries? | `agentic_p2_calibration_dev_v1.json`: 14 of 14 answerable dev queries already return an expected source in the top 5 (0 first-pass misses); 0 of 20 return nothing | No headroom measured. The first pass is already at ceiling on this split. |
| Can a W2/W3 threshold be calibrated? | Same report: the pre-set rules need ≥5 misses and ≥5 hits; there are 0 misses | **No**. No threshold is supported, so none is set. Observed top logits of *hits* range −4.2 to 6.1, so a low score is not evidence of a miss. |
| Would W1 ever fire on real data? | W1 fired on 0 of 20 dev queries and 0 of 47 golden queries | It guards a corner case (an eligibility filter that leaves no corpus), not the common path. |
| Does the retry mechanism do harm when it does run? | `agentic_p2_golden_regression_v1.json`: retry **forced on all 47** golden queries with a scripted rewriter: Hit@5 1.0 → 1.0, MRR 0.9744 → 0.9744, forbidden-source violations 0 → 0, cross-tenant 0 → 0; the retry added a source to 3 of 47 and lowered nothing. Dev split: same, 0 added | The merge is safe. This tests the **mechanism**, not a language model's rewrites. |
| Was the model's rewrite quality measured? | **No.** No live rewrite call was made in Phase 2. | Unknown. |
| Does the baseline retrieval still behave exactly as before? | The existing 47-query evaluation re-run (new file, not the historical report): per-query top documents identical for all 47; every system's metrics identical | Unchanged. |

## What would change this decision

The rule fixed in advance (docs/09 section 7.3): enable by default only if held-out recall improves by more
than the sampling noise stated in the report, with forbidden-source violations at 0 and acceptable token and
latency cost. Given the ceiling effect above, "no measurable gain" is the likely honest outcome and is
acceptable.

## Held-out evaluation: **NOT RUN**

The harness exists (`python -m app.evaluation.agentic heldout`) and the held-out split was **not opened, read
or used** for any threshold, prompt or scorer. It refuses to run without `--confirm-heldout <token>` and
refuses the live rewriter without `RUN_LIVE_GROQ_TESTS=1`. It needs a separate, explicit owner authorisation,
which should include the expected token cost (about 0.7–1k tokens per rewrite call, only for queries the
assessment calls weak; with W1 alone that is expected to be close to zero).

## Limitations

- The "mocked" arms use a deterministic stand-in rewriter (a function of the query text only). They show the
  merge, the filters and the validators are safe; they say nothing about how good model-written queries are.
- Calibration probes one query per ticket (the ticket text), not the full up-to-five-query first pass.
- The dev split has 20 queries (14 answerable); with 0 misses the calibration is uninformative by construction.
- Authored by the same agent that wrote the code under test (see `MANIFEST.json`); not independent.
