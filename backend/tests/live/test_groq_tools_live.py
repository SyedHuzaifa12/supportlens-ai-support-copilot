"""LIVE Groq native tool-calling tests: OPT-IN. They call the real API with your real key and spend quota.

    RUN_LIVE_GROQ_TESTS=1 LIVE_LLM_MODEL=openai/gpt-oss-20b pytest tests/live/test_groq_tools_live.py -q -s

Expected cost (estimates, not measurements; the second test prints the real numbers it used):

* ``test_live_adapter_tool_round_trip``     2 requests, about 0.5-1k tokens.
* ``test_live_evidence_agent_on_a_seeded_ticket``   up to 4 requests per run, about 4-9k tokens per run
  (one run per seeded scenario it is given; the default is one: NS-1001).

The key is read from ``GROQ_API_KEY`` (any capitalisation, as the application's settings do) or from the
repository-root ``.env``; the model from ``LIVE_LLM_MODEL`` or ``LLM_MODEL``. Results of these tests are
*live-provider* results and never required by the normal suite. They assert invariants (bounds, scope,
valid traces), not answer quality, and they never print the key or any prompt.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.agents.llm import build_llm_service
from app.agents.tools.registry import tool_schemas
from app.core.config import Settings
from app.schemas.agentic import ExecutionMode, ToolStatus
from app.seed import ids
from tests.support.agent_runner import NS, classify, snapshot
from tests.support.tool_mock import make_deps

pytestmark = pytest.mark.live_groq
ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    if os.environ.get("RUN_LIVE_GROQ_TESTS") != "1":
        pytest.skip("live Groq tests are opt-in: set RUN_LIVE_GROQ_TESTS=1")
    overrides: dict[str, Any] = {"database_url": "postgresql+psycopg://u:p@h/d"}
    if os.environ.get("LIVE_LLM_MODEL"):
        overrides["llm_model"] = os.environ["LIVE_LLM_MODEL"]
    settings = Settings(_env_file=str(ROOT_ENV), **overrides)
    if not settings.llm_configured:
        pytest.skip("a Groq key and a model (LIVE_LLM_MODEL or LLM_MODEL) are required")
    return settings


def test_live_adapter_tool_round_trip(live_settings: Settings) -> None:
    """The application's own adapter, one real tool-call request and its follow-up."""
    llm = build_llm_service(live_settings)
    assert getattr(llm, "supports_native_tools", False) is True
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "TASK: live\nCollect evidence with the tools. Reply DONE when finished.",
        },
        {"role": "user", "content": "A CRM sync stopped. Check the integration status first."},
    ]
    step = llm.chat_with_tools(
        task="live", messages=messages, tools=tool_schemas(), max_output_tokens=600
    )  # type: ignore[attr-defined]
    print(f"LIVE {llm.model}: finish={step.finish_reason} calls={[c.name for c in step.tool_calls]} "
          f"tokens={step.usage.input_tokens}/{step.usage.output_tokens}")  # fmt: skip
    assert step.finish_reason in ("tool_calls", "stop") and step.usage.input_tokens > 0
    for c in step.tool_calls:
        assert c.name in {t["function"]["name"] for t in tool_schemas()}
    if step.tool_calls:
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments_json},
                    }
                    for c in step.tool_calls
                ],
            }
        )
        for c in step.tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c.id,
                    "content": '{"status":"ok","data":{"status":"auth_expired"}}',
                }
            )
        follow = llm.chat_with_tools(
            task="live", messages=messages, tools=tool_schemas(), max_output_tokens=600
        )  # type: ignore[attr-defined]
        assert follow.finish_reason in ("stop", "tool_calls")


def test_live_evidence_agent_on_a_seeded_ticket(
    live_settings: Settings, db_session: Session, seeded_db_url: str
) -> None:
    """The whole Evidence Agent against the real model and the seeded NS-1001 data (no downstream nodes)."""
    from app.agents.evidence_agent import run_evidence_agent

    snap = snapshot(db_session, "NS-1001", NS)
    llm = build_llm_service(live_settings)
    deps = make_deps(
        seeded_db_url, None, tenant_id=ids.tenant_id(NS), ticket_id=snap.ticket_id, llm=llm,
        deadline_seconds=180.0,
    )  # fmt: skip
    outcome = run_evidence_agent(
        deps=deps, tenant=ids.tenant_id(NS), ticket=snap, classification=classify("AUTHENTICATION")
    )
    s = outcome.summary
    print(
        f"LIVE evidence agent {llm.model}: mode={s.mode_used} stop={s.stop_reason} requests={s.requests_used} "
        f"calls={[t.tool_name + ':' + t.status.value for t in outcome.traces]} floor={s.floor_backfilled} "
        f"tokens={s.input_tokens}/{s.output_tokens} latency_ms={s.latency_ms}"
    )
    # invariants only: bounds, scope and a well-formed trace - never answer quality
    assert s.requests_used <= 4 and s.tool_calls_total <= 6 + 4 + 3  # model calls + floor rows
    assert s.scope_override_attempts == 0, "the model tried to set a trusted scope field"
    assert outcome.context.connector is not None and outcome.context.sync_events  # the floor held
    for t in outcome.traces:
        assert t.status in ToolStatus and t.execution_mode in ExecutionMode
        assert t.arguments_summary.get("limit", 1) <= 10
    assert s.mode_used in ("agent", "fallback")
