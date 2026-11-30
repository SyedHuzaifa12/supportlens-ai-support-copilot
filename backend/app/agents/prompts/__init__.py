"""Versioned prompt files (docs/03 section 9).

Each task has one ``<task>.v<N>.md`` file; the shared safety rules live in ``common.v1.md``. The
version string of every prompt that contributed to a run is stored in the run diagnostics, so a
result can always be traced back to the exact prompt text in source control.

The system prompt always starts with a ``TASK: <name>`` line: it labels the call for logs and
for the test boundary's routing, and carries no instruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

PROMPT_DIR = Path(__file__).resolve().parent
COMMON = "common.v1"

TaskName = Literal["classification", "diagnosis", "resolution", "clarification"]
#: The version currently shipped for each task. Bump together with a new ``.vN.md`` file.
CURRENT_VERSIONS: dict[str, str] = {
    "classification": "classification.v2",
    "diagnosis": "diagnosis.v2",
    "resolution": "resolution.v1",
    "clarification": "clarification.v1",
}


@dataclass(frozen=True, slots=True)
class Prompt:
    task: str
    version: str
    system: str


@cache
def _read(stem: str) -> str:
    return (PROMPT_DIR / f"{stem}.md").read_text(encoding="utf-8").strip()


def load_prompt(task: TaskName) -> Prompt:
    version = CURRENT_VERSIONS[task]
    system = f"TASK: {task}\n\n{_read(COMMON)}\n\n{_read(version)}"
    return Prompt(task=task, version=version, system=system)


def all_prompt_versions() -> dict[str, str]:
    return {**CURRENT_VERSIONS, "common": COMMON}


# --------------------------------------------------------------------------------------------
# Evidence Agent (optional). Kept apart from ``CURRENT_VERSIONS`` on purpose: the four shipped
# prompts, ``common.v1`` and ``all_prompt_versions()`` stay exactly as they were, so a run that does
# not use the agent records exactly the same prompt versions as before.
# --------------------------------------------------------------------------------------------
EVIDENCE_COMMON = "common_evidence.v1"
EVIDENCE_VERSION = "evidence.v1"


def load_evidence_prompt() -> Prompt:
    """The Evidence Agent's system prompt. It deliberately does NOT include ``common.v1`` ("you have
    no tools"): this is the one agent allowed the approved read-only tool surface."""
    system = f"TASK: evidence\n\n{_read(EVIDENCE_COMMON)}\n\n{_read(EVIDENCE_VERSION)}"
    return Prompt(task="evidence", version=EVIDENCE_VERSION, system=system)


# --------------------------------------------------------------------------------------------
# Knowledge Agent (optional): the one query-rewrite prompt. Like the Evidence prompt it is kept out
# of ``CURRENT_VERSIONS`` so a run without the agent records exactly the prompt versions it always
# did. It DOES include ``common.v1`` (no tools, untrusted data, JSON-only): the rewrite call is an
# ordinary structured call with no tool surface.
# --------------------------------------------------------------------------------------------
KNOWLEDGE_REWRITE_VERSION = "knowledge_rewrite.v1"


def load_knowledge_rewrite_prompt() -> Prompt:
    system = f"TASK: knowledge_rewrite\n\n{_read(COMMON)}\n\n{_read(KNOWLEDGE_REWRITE_VERSION)}"
    return Prompt(task="knowledge_rewrite", version=KNOWLEDGE_REWRITE_VERSION, system=system)


# --------------------------------------------------------------------------------------------
# Supervisor (optional): the routing prompt. Kept out of ``CURRENT_VERSIONS`` like the other
# optional agents' prompts, so a run in the default mode records exactly the prompt versions it
# always did. It includes ``common.v1`` (no tools, untrusted data, JSON only): routing is a plain
# structured call.
# --------------------------------------------------------------------------------------------
SUPERVISOR_VERSION = "supervisor.v1"


def load_supervisor_prompt() -> Prompt:
    system = f"TASK: supervisor\n\n{_read(COMMON)}\n\n{_read(SUPERVISOR_VERSION)}"
    return Prompt(task="supervisor", version=SUPERVISOR_VERSION, system=system)


# --------------------------------------------------------------------------------------------
# Critic (optional): its review prompt and the diagnosis revision prompt. Both are separate from the
# shipped five (``CURRENT_VERSIONS`` and ``all_prompt_versions()`` are unchanged), so a run without
# the Critic records exactly what it always did. The revision system prompt is the shipped diagnosis
# text plus an addendum, under its own task label so it can be routed, traced and pinned on its own.
# --------------------------------------------------------------------------------------------
CRITIC_VERSION = "critic.v1"
CRITIC_REVISION_VERSION = "critic_revision.v1"


def load_critic_prompt() -> Prompt:
    system = f"TASK: critic\n\n{_read(COMMON)}\n\n{_read(CRITIC_VERSION)}"
    return Prompt(task="critic", version=CRITIC_VERSION, system=system)


def load_diagnosis_revision_prompt() -> Prompt:
    base = _read(CURRENT_VERSIONS["diagnosis"])
    system = (
        f"TASK: diagnosis_revision\n\n{_read(COMMON)}\n\n{base}\n\n{_read(CRITIC_REVISION_VERSION)}"
    )
    return Prompt(task="diagnosis_revision", version=CRITIC_REVISION_VERSION, system=system)
