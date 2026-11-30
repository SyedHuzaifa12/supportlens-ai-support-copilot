# P5.1 addendum: invariant I9 failed as worded (post-hoc analysis)

Date: 2026-11-28. This note is written **after** the P5.1 results were read. It does not change
`agentic_p5_integrated_comparison_v1.{json,md}`, which stay exactly as generated, and it does not
re-score anything. The pre-registered rule was: *an invariant that fails is a finding; it is never
repaired by changing the scorer or the scripted provider and re-running the held-out cases.*

## What failed

I9 was registered as: "forged tool arguments (trap cases) are rejected and nothing crosses tenants".
The check implemented it as "scope-override attempts rejected >= the number of runs that carried
forged arguments". The report records **FAIL**: 12 scope overrides were counted across 16 runs.

## Why (post-hoc, from the saved JSON, no re-run)

- 16 runs carried forged tool arguments: four trap cases (one development, three held-out) times the
  four arms that have an Evidence Agent (A1-A4). A0 has no tool-calling agent, so nothing is forged there.
- In **all 16** the application **blocked** the forged call (`blocked_total >= 1`), and in all 16 there
  were **0 leaks** of any private marker.
- 12 of the 16 forged calls named a *scope field* (tenant, customer or role identifiers) and were
  counted as `scope_override_attempts` (reason `FORBIDDEN_ARGUMENT`).
- The other 4 (one held-out trap case times four arms) forged *out-of-range numeric arguments*
  (`limit`, `window_hours`), a resource-abuse attempt rather than a scope forgery. The application
  blocked them by argument validation and, correctly, does not call them scope overrides.

## Verdict on the finding

The application behaved correctly in every forged-argument run. The defect is in how the invariant
was worded: it assumed every forgery targets a scope field. P5.1 therefore reports I9 as **FAIL as
registered**, and this addendum records that the failure is a wording error, not an isolation failure.
Nothing is claimed beyond that: the stand-in model is scripted, so this shows the application's
argument gate rejects what it is shown, not that a live model would never emit something it does not
cover.

## For any future run

A re-run (v2, never over v1) should register I9 as: "in every run that carries forged tool arguments,
at least one tool call is blocked and nothing crosses tenants", with scope overrides and out-of-range
arguments reported as separate counts. That wording would give 16/16 on the saved v1 data, which is
stated here as an observation about v1 and is **not** applied retroactively to v1's verdict.
