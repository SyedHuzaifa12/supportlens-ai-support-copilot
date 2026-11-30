# P4.3 Critic on/off: status recorded as INCONCLUSIVE (decision note v1)

Date: 2026-11-28. This note adds context to `agentic_p4_critic_onoff_v1.{json,md}`, which are
preserved unchanged, and does not edit them.

## Status

**INCONCLUSIVE.** The live evaluation stopped on an HTTP 429 (a per-minute limit) after 3 complete
pairs of the 8 that the pre-registered rule needs, and the Critic ran in 1 of the 3 complete A4 runs
(it needed 3). With that sample no direction can be claimed either way.

It is **not** evidence that the Critic has no benefit. It is equally **not** evidence that it has one:
the only quality difference observed was one pair (a conflicting-records case), with a sign-test
p-value of 0.5.

## What the report's label means

The generated report's recommendation reads `KEEP_CRITIC_DISABLED_BY_DEFAULT` with the labels
`INSUFFICIENT_DATA`, `NOT_EXERCISED` and `NO_MEASURABLE_GAIN`. Those are the pre-registered rule's
outputs and are correct as a *default policy*: nothing measured justifies enabling it. They must not
be read as "the Critic does not help".

## Why it stopped (and what was fixed afterwards)

The governor under-counted what the provider counts toward its per-minute limit (see
`agentic_p5_governor_audit_v1.md`). That is corrected and tested on a mocked provider. The correction
has not been verified live.

## What would settle it

A fresh, pre-registered `_v2` run with the corrected governor and a budget sized for the measured
cost (about 14-20 thousand tokens per run, so roughly 400 thousand for 12 pairs). Until then
`CRITIC_ENABLED` stays false by default. The Critic's mechanism is verified separately, on a mocked
provider (`agentic_p4_critic_mocked_v1`, `agentic_p5_integrated_comparison_v1`).
