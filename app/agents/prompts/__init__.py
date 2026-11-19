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
