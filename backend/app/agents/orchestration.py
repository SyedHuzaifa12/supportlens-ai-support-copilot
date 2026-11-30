"""Which configuration of the workflow produced a run.

The key is stored in ``analysis_runs.input_snapshot`` and compared before a cached or in-progress
run is handed back, so a result produced with one configuration is never presented as the result of
another (docs/09 section 8.7). Runs stored before this key existed were produced by the original
deterministic workflow, so a missing key means :data:`BASELINE_ORCHESTRATION_KEY`.
"""

from __future__ import annotations

from typing import Any

BASELINE_ORCHESTRATION_KEY = "deterministic|ev0|kn0|cr0|v1"


def orchestration_key(settings: Any) -> str:
    """``<mode>|ev<0|1>|kn<0|1>|cr<0|1>|v1``.

    Later phases add their flags to the settings; until they exist those positions are fixed at
    0 / ``deterministic`` so the key format never changes.
    """
    mode = getattr(settings, "orchestration_mode", "deterministic")
    evidence = int(bool(getattr(settings, "evidence_agent_enabled", False)))
    knowledge = int(bool(getattr(settings, "knowledge_agent_enabled", False)))
    critic = int(bool(getattr(settings, "critic_enabled", False)))
    return f"{mode}|ev{evidence}|kn{knowledge}|cr{critic}|v1"
