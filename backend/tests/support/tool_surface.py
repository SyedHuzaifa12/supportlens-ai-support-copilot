"""The scoped "tool surface" check used by the workflow security tests (docs/09 section 6.6).

For every request the application sent to the provider:

* **non-Evidence tasks** (classification, diagnosis, resolution, clarification, knowledge_rewrite) may carry
  no tool definition at all, and their system prompt must be exactly the shipped text;
* the **Evidence** task, when it is explicitly allowed, may carry exactly the six approved tool schemas, with
  ``tool_choice="auto"``, no parallel calls, no ``response_format``, and its own system prompt;
* every outbound call goes to ``/chat/completions`` and nowhere else.
"""

from __future__ import annotations

from collections.abc import Iterable

from app.agents.prompts import (
    load_critic_prompt,
    load_diagnosis_revision_prompt,
    load_evidence_prompt,
    load_knowledge_rewrite_prompt,
    load_prompt,
    load_supervisor_prompt,
)
from app.agents.tools.registry import TOOLS, tool_schemas
from tests.support.groq_mock import RoutedTransport

TOOL_FIELDS = frozenset(
    {"tools", "tool_choice", "functions", "function_call", "parallel_tool_calls"}
)
SHIPPED_TASKS = ("classification", "diagnosis", "resolution", "clarification")


def assert_tool_surface(
    transport: RoutedTransport, allowed_tasks: Iterable[str] = frozenset()
) -> None:
    allowed = frozenset(allowed_tasks)
    assert allowed <= {"evidence"}, "only the Evidence Agent may ever be allowed a tool surface"
    baseline = {t: load_prompt(t).system for t in SHIPPED_TASKS}  # type: ignore[arg-type]
    # the Knowledge Agent's rewrite is an ordinary structured call: no tools, its own shipped prompt
    baseline["knowledge_rewrite"] = load_knowledge_rewrite_prompt().system
    baseline["supervisor"] = load_supervisor_prompt().system  # likewise: routing is a plain call
    baseline["critic"] = load_critic_prompt().system  # the Critic and its revision: plain calls
    baseline["diagnosis_revision"] = load_diagnosis_revision_prompt().system
    for request in transport.requests:
        task = RoutedTransport.task_of(request)
        system = next(m["content"] for m in request["messages"] if m["role"] == "system")
        if task in allowed:
            assert system == load_evidence_prompt().system
            assert (
                request["tools"] == tool_schemas()
            )  # exactly the approved six, exactly as approved
            assert [t["function"]["name"] for t in request["tools"]] == list(TOOLS)
            assert request["tool_choice"] == "auto"
            assert request.get("parallel_tool_calls") in (None, False)
            assert not {"response_format", "functions", "function_call"} & set(request)
        else:
            assert not TOOL_FIELDS & set(request), f"{task} must not carry a tool surface"
            assert system == baseline[task]  # the shipped prompt, nothing injected
    assert all(
        url.endswith("/chat/completions") for url in transport.urls
    )  # the only outbound calls
