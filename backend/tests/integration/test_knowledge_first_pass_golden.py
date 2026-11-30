"""Golden equivalence of the first-pass retrieval (docs/09 P2.1).

``tests/golden/knowledge_first_pass_v1.json`` was captured from the *unmodified* ``retrieve_knowledge`` node
(before the first pass was extracted into a reusable function) with the knowledge agent not existing yet. It
records, for each seeded scenario, every ``RetrievalService.retrieve`` call the node made (query text, order,
tenant, filters, top-k, query-id suffix) and the persisted ``knowledge_citations`` and ``retrieval`` summary
(latency excluded). With ``KNOWLEDGE_AGENT_ENABLED=false`` the refactored node must reproduce it exactly.

The capture mode only ever *creates* the file; it refuses to overwrite one that exists, so the golden cannot
drift to match a changed implementation:

    CAPTURE_FIRST_PASS_GOLDEN=1 pytest tests/integration/test_knowledge_first_pass_golden.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from app.rag.pipeline import RetrievalService
from tests.support.workflow_helpers import analyse, get_run, scenario_client

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "knowledge_first_pass_v1.json"
REFS = ["NS-1001", "NS-1002", "NS-1003", "NS-1004"]


def _jsonable(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def observe(
    db_url: str, ref: str, monkeypatch: pytest.MonkeyPatch, **settings: Any
) -> dict[str, Any]:
    """Run one scenario through the real API and record what retrieval did and returned."""
    calls: list[dict[str, Any]] = []
    original = RetrievalService.retrieve

    def spy(self: RetrievalService, session: Any, tenant_id: Any, query: str, **kw: Any) -> Any:
        qid = str(kw.get("query_id", ""))
        calls.append(
            {
                "tenant": str(tenant_id),
                "query": query,
                "query_id_suffix": qid.split("-", 1)[-1],
                **{k: _jsonable(v) for k, v in sorted(kw.items()) if k != "query_id"},
            }
        )
        return original(self, session, tenant_id, query, **kw)

    with monkeypatch.context() as scoped:  # one spy per scenario: spies must never stack
        scoped.setattr(RetrievalService, "retrieve", spy)
        client, _ = scenario_client(db_url, ref, **settings)
        with client:
            run = get_run(client, analyse(client, ref)["run_id"])
    retrieval = {k: v for k, v in run["retrieval"].items() if k != "latency_ms"}
    return {
        "retrieve_calls": calls,
        "knowledge_citations": run["knowledge_citations"],
        "retrieval": retrieval,
    }


def test_capture_or_skip(workflow_db_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Creates the golden once, on request, from the unmodified node; otherwise a no-op."""
    if os.environ.get("CAPTURE_FIRST_PASS_GOLDEN") != "1":
        pytest.skip("capture mode is off")
    assert not GOLDEN.exists(), "the golden already exists and must never be regenerated"
    data = {ref: observe(workflow_db_url, ref, monkeypatch) for ref in REFS}
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden not captured yet")
@pytest.mark.parametrize("ref", REFS)
def test_first_pass_is_identical_to_the_captured_baseline(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[ref]
    now = observe(workflow_db_url, ref, monkeypatch)
    assert now["retrieve_calls"] == golden["retrieve_calls"]
    assert now["knowledge_citations"] == golden["knowledge_citations"]
    assert now["retrieval"] == golden["retrieval"]
