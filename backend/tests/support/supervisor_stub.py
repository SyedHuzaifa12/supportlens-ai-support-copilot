"""A scripted LLM for the Supervisor tests (tests only).

It implements just ``generate_structured`` and returns, for each call, whatever the script says: a proposal
(which may deliberately *not* satisfy the per-call schema, to prove the code gate re-validates), an error, or
a malformed-output failure. Every call is recorded so tests can prove how many were made and what they saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.agents.llm import InvalidAgentOutput, LLMProviderUnavailable
from app.agents.llm_base import StructuredResult
from app.agents.supervisor import RouteDecision
from app.schemas.analysis import LLMUsage

USAGE = {"input_tokens": 400, "output_tokens": 40}


def proposal(worker: Any, reason: str = "RETRIEVAL_WEAK") -> RouteDecision:
    """A decision that *bypasses* validation (``model_construct``): the gate must catch it."""
    return RouteDecision.model_construct(
        next_worker=worker, reason_code=reason, concise_reason="because"
    )


@dataclass
class StubLLM:
    script: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = "stub-model"
    structured_mode: str = "stub"

    def generate_structured(self, **kw: Any) -> Any:
        self.calls.append(kw)
        if not self.script:
            raise AssertionError("an LLM call was made that the test did not expect")
        step = self.script[min(len(self.calls), len(self.script)) - 1]
        if isinstance(step, Exception):
            step.usage = LLMUsage(calls=1, **USAGE)  # type: ignore[attr-defined]
            raise step
        usage = LLMUsage(calls=1, **USAGE)
        return StructuredResult(parsed=step, usage=usage, mode="stub", model=self.model)


def provider_down() -> Exception:
    return LLMProviderUnavailable("down")


def bad_output() -> Exception:
    return InvalidAgentOutput("not a route")


class NoCallsLLM(StubLLM):
    """Fails the test if the supervisor ever calls the model (the forced-step guarantee)."""

    def generate_structured(self, **kw: Any) -> Any:
        raise AssertionError(f"the supervisor must not call the model here: {kw.get('task')}")
