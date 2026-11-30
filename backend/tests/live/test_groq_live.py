"""LIVE Groq smoke tests: OPT-IN. They call the real API with your real key and spend quota.

    RUN_LIVE_GROQ_TESTS=1 LIVE_LLM_MODEL=<model id> pytest tests/live -q

The key is read from ``GROQ_API_KEY`` or your ``.env``; the model from ``LIVE_LLM_MODEL`` (or
``LLM_MODEL`` in ``.env``). Results of these tests are *live-provider* results. They are skipped in
the normal suite, and are never required for it.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from app.agents.llm import build_llm_service
from app.core.config import Settings
from app.schemas.analysis import DiagnosisResult, LLMResolutionDraft, TicketClassification

pytestmark = pytest.mark.live_groq


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    if os.environ.get("RUN_LIVE_GROQ_TESTS") != "1":
        pytest.skip("live Groq tests are opt-in: set RUN_LIVE_GROQ_TESTS=1")
    overrides: dict[str, Any] = {"database_url": "postgresql+psycopg://u:p@h/d"}
    if os.environ.get("LIVE_LLM_MODEL"):
        overrides["llm_model"] = os.environ["LIVE_LLM_MODEL"]
    settings = Settings(_env_file=".env", **overrides)
    if not settings.llm_configured:
        pytest.skip("GROQ_API_KEY and a model (LIVE_LLM_MODEL or LLM_MODEL) are required")
    return settings


def test_the_configured_model_is_available_to_this_key(live_settings: Settings) -> None:
    llm = build_llm_service(live_settings)
    ids = [m["id"] for m in llm.list_models()]
    assert llm.model in ids, f"{llm.model} is not offered to this key; available: {ids}"


def test_live_classification_with_structured_output(live_settings: Settings) -> None:
    llm = build_llm_service(live_settings)
    result = llm.generate_structured(
        task="live",
        system="TASK: live\nClassify the ticket. Reply with JSON only.",
        user="<ticket>The connector shows auth_expired and logs show invalid_grant.</ticket>"
        "<known_integrations>\n- crm_sync\n</known_integrations>",
        schema=TicketClassification,
    )
    assert result.parsed.issue_category == "AUTHENTICATION" and result.usage.input_tokens > 0
    print(
        f"LIVE {llm.model}: mode={result.mode} tokens={result.usage.input_tokens}/{result.usage.output_tokens}"
    )


def test_live_diagnosis_and_resolution_respect_the_evidence_id_enum(
    live_settings: Settings,
) -> None:
    llm = build_llm_service(live_settings)
    ids = ["connector:aaaa", "sync_event:bbbb", "kb:cccc"]
    allowed = "<allowed_evidence_ids>\n" + "\n".join(ids) + "\n</allowed_evidence_ids>"
    diagnosis = llm.generate_structured(
        task="live",
        system="TASK: live\nDiagnose using only the evidence. Reply with JSON only.",
        user='<evidence id="connector:aaaa" type="CUSTOMER_RECORD">connector_status=auth_expired</evidence>\n'
        '<evidence id="sync_event:bbbb" type="SYNC_EVENT">token_refresh failure invalid_grant</evidence>\n'
        '<evidence id="kb:cccc" type="KNOWLEDGE_CHUNK">invalid_grant means reauthorise the connector</evidence>\n'
        + allowed,
        schema=DiagnosisResult,
        evidence_ids=ids,
    )
    assert set(diagnosis.parsed.cited_ids()) <= set(ids)
    resolution = llm.generate_structured(
        task="live",
        system="TASK: live\nDraft a resolution. Never propose a retry on an expired credential. JSON only.",
        user="Diagnosis: credential expired (invalid_grant). Reauthorise first.\n" + allowed,
        schema=LLMResolutionDraft,
        evidence_ids=ids,
    )
    assert set(resolution.parsed.cited_evidence_ids) <= set(ids)
