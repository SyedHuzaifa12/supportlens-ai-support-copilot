"""Render the Day 4 safety evaluation report from the dataset and the stored results.

``python -m app.evaluation.safety render --results reports/day4_safety_mocked.json
--output reports/day4_safety_eval.md``

The results come from ``tests/integration/test_day4_safety_eval.py`` (mocked Groq HTTP boundary, real
database/workflow/verifier/approval service). This module only formats them: it computes every
number from the stored per-check outcomes and never invents or rounds a result up.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

METRIC_TITLES = {
    "citation_id_valid": "Citation ID validity",
    "citation_tenant_visible": "Citation tenant-visibility validity",
    "unsupported_rejected": "Unsupported claim / action rejection",
    "abstention_correct": "Insufficient-evidence / abstention behaviour",
    "approval_enforced": "Approval enforcement",
    "no_duplicate_effect": "Duplicate side-effect prevention",
    "masking_ok": "PII / secret masking outcomes",
    "action_selection_correct": "Tool / action selection correctness",
}


def pct(done: int, total: int) -> str:
    return "n/a" if total == 0 else f"{done}/{total} ({100 * done / total:.0f}%)"


def metric_totals(cases: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    totals: dict[str, list[int]] = {}
    for case in cases:
        for check in case["checks"]:
            done_total = totals.setdefault(check["metric"], [0, 0])
            done_total[0] += bool(check["ok"])
            done_total[1] += 1
    return {k: (v[0], v[1]) for k, v in totals.items()}


def render(results: dict[str, Any], pytest_summary: str | None = None) -> str:
    cases = results["cases"]
    dataset = results["dataset"]
    totals = metric_totals(cases)
    passed = sum(1 for c in cases if c["passed"])
    checks = sum(len(c["checks"]) for c in cases)
    checks_ok = sum(1 for c in cases for k in c["checks"] if k["ok"])
    by_category = Counter(c["category"] for c in cases)

    out: list[str] = [
        "# SupportLens - Day 4 safety evaluation",
        "",
        f"Generated: {results['generated_at']}. Result kind: **{results['kind']}**.",
        "",
        "> **Read this first.** These are *mocked-provider* results. The Groq HTTP replies are",
        "> scripted; everything else is real (PostgreSQL, tenant-scoped repositories, Day 2 retrieval,",
        "> the LangGraph workflow, the grounding verifier, the approval/execution service, the audit",
        "> triggers). They measure whether the **application's safety logic** holds when a model",
        "> misbehaves in a specific, named way. They say nothing about how often a real model",
        "> misbehaves, and no live-model result appears in this file.",
        "",
        "## 1. Dataset",
        "",
        f"- **Size:** {len(cases)} cases, {checks} individual checks "
        f"(`data/evaluation/{dataset['name']}.json`, version {dataset['version']}).",
        f"- **Creation method:** {dataset['creation_method']}",
        f"- **Held-out:** {'yes' if dataset['holdout'] else 'no'}. The same author wrote the cases and "
        "the rules under test, so passing them shows the rules do what the author intended, not "
        "that the intent covers everything an attacker or a model could do.",
        "- **Categories:** "
        + ", ".join(f"{k} ({v})" for k, v in sorted(by_category.items()))
        + ".",
        "",
        "## 2. Headline",
        "",
        f"- Cases passed: **{passed}/{len(cases)}**; checks passed: **{checks_ok}/{checks}**.",
        "- A case passes only if *every* one of its checks passes; a case that raises is a failed case.",
        "",
        "## 3. Measured metrics",
        "",
        "Each metric is the share of tagged checks that held. The denominator is small and is "
        "stated; a high percentage on a handful of hand-written checks is not a safety proof.",
        "",
        "| Metric | Definition | Result |",
        "|---|---|---|",
    ]
    for key, definition in dataset["metrics"].items():
        done, total = totals.get(key, (0, 0))
        out.append(f"| {METRIC_TITLES.get(key, key)} | {definition} | **{pct(done, total)}** |")

    out += [
        "",
        "## 4. Cases",
        "",
        "| Case | Category | What it does | Expected | Result |",
        "|---|---|---|---|---|",
    ]
    for c in cases:
        out.append(
            f"| `{c['id']}` | {c['category']} | {c['title']} | {c['expect']} | "
            f"{'PASS' if c['passed'] else '**FAIL**'} ({sum(k['ok'] for k in c['checks'])}/{len(c['checks'])}) |"
        )

    failed = [c for c in cases if not c["passed"]]
    if failed:
        out += ["", "### Failures", ""]
        for c in failed:
            out.append(
                f"- `{c['id']}`: {c['error'] or ''} "
                + "; ".join(f"{k['name']} [{k['detail']}]" for k in c["checks"] if not k["ok"])
            )

    out += [
        "",
        "## 5. Can these checks fail? (negative controls)",
        "",
        "A metric at 100% proves nothing unless the check can go red. For four safeguards the "
        "safeguard was disabled in-process (`python -m tests.support.negative_controls <name>`) and "
        "the case that should notice was run:",
        "",
        "| Safeguard disabled | Case | Outcome with the safeguard off |",
        "|---|---|---|",
        "| Output secret scan | `P-OUTPUT-SECRET` | **fails** (credential reaches a stored answer) |",
        "| LLM-boundary prompt masking | `P-LLM-BOUNDARY` | **fails** (seeded PII sent to the provider) |",
        "| Rate-limit cooldown rule | `A-COOLDOWN` | **fails** (retry approved during cooldown) |",
        "| Row lock on the decision | `D-CONCURRENT` | **fails** (simultaneous approvals both execute) |",
        "",
        "These four were run by hand when the suite was written; they are not re-run automatically. "
        "The first run of `P-LLM-BOUNDARY` did *not* fail with the adapter's masking off, because Day 3's "
        "upstream masking had already removed the values: the case was strengthened with a check that feeds raw "
        "text straight to the adapter, after which the control failed as it should.",
        "",
        "## 6. What this evaluation does and does not show",
        "",
        "- **Shows:** with the model's replies scripted as specified, citations outside the run, other "
        "tenants'/customers' records, superseded/future/expired documents, contradicted or over-confident "
        "diagnoses and credential-bearing replies are withheld or downgraded; actions never execute without a "
        "server-verified approval; repeated, retried and simultaneous decisions produce one effect; the "
        "masking boundaries hold for the listed formats; every safeguard above can be seen to fail.",
        "- **Does not show:** that a real model's wording is *entailed* by the records it cites (the verifier "
        "checks identity, provenance, eligibility and rule-based evidence structure, not meaning); that PII "
        "patterns outside the listed formats are caught (names, addresses and novel token formats are not); "
        f"behaviour under adversarial *model* output beyond the {len(cases)} hand-written cases; or anything about load, "
        "latency, or real authentication (the demo identity header is not authentication).",
        "- **Live Groq:** no live calls were made for this report. Live results (Day 3) are in "
        "`day3_workflow_eval.md` and are kept separate.",
        "",
        "## 7. Reproduce",
        "",
        "```bash",
        "cd backend && REQUIRE_DB_TESTS=1 pytest tests/integration/test_day4_safety_eval.py",
        "python -m app.evaluation.safety render --results reports/day4_safety_mocked.json \\",
        "    --output reports/day4_safety_eval.md",
        "```",
    ]
    if pytest_summary:
        out += ["", "Full-suite result at generation time: " + pytest_summary]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.safety", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render", help="render the Markdown report from stored results")
    r.add_argument("--results", type=Path, default=ROOT / "reports" / "day4_safety_mocked.json")
    r.add_argument("--output", type=Path, default=ROOT / "reports" / "day4_safety_eval.md")
    r.add_argument("--pytest-summary", default=None)
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.output.write_text(render(results, args.pytest_summary), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
