"""Evaluation helpers for the agentic upgrade (docs/09_AGENTIC_UPGRADE_IMPLEMENTATION_PLAN.md).

Phase 0 only contains the integrity tooling in :mod:`app.evaluation.agentic.manifest`: it pins the
historical reports and freezes the evaluation datasets so later phases cannot silently change the
evidence they are measured against. Nothing here touches the analysis workflow.
"""
