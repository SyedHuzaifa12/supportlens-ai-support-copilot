"""A recording spy around ``RetrievalService.retrieve`` for the Knowledge Agent tests (tests only)."""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import Any

import pytest

from app.rag.pipeline import RetrievalService
from tests.support.groq_mock import RoutedTransport, chat_completion
from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for

#: The real ``retrieve``, captured once: a second ``install`` in the same test replaces the first spy
#: instead of wrapping it (which would make the first spy record the second run's calls too).
_PRISTINE_RETRIEVE = RetrievalService.retrieve
GOOD = "CRM OAuth refresh token expired reauthorise connector"
REWRITE_OK = chat_completion(
    {"rewritten_query": GOOD, "strategy": "USE_ERROR_CODES", "rationale": "Use the auth terms."}
)


class Spy:
    """Records every ``RetrievalService.retrieve`` call; optionally empties or breaks the first pass."""

    def __init__(self, mode: str = "real") -> None:
        self.mode = mode  # real | empty_first | raise_all
        self.calls: list[dict[str, Any]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = _PRISTINE_RETRIEVE  # never the current attribute: spies must not stack
        spy = self

        def patched(
            service: RetrievalService, session: Any, tenant_id: Any, query: str, **kw: Any
        ) -> Any:
            qid = str(kw.get("query_id", ""))
            suffix = qid.split("-", 1)[-1]
            spy.calls.append(
                {
                    "tenant": str(tenant_id),
                    "query": query,
                    "suffix": suffix,
                    **{
                        k: v.isoformat() if isinstance(v, datetime) else v
                        for k, v in sorted(kw.items())
                        if k != "query_id"
                    },
                }
            )
            if spy.mode == "raise_all":
                raise RuntimeError("retrieval backend is down")
            result = original(service, session, tenant_id, query, **kw)
            if spy.mode == "empty_first" and suffix.startswith("q"):
                return dataclasses.replace(
                    result,
                    ranked=[],
                    evidence=dataclasses.replace(result.evidence, items=[]),
                )
            return result

        monkeypatch.setattr(RetrievalService, "retrieve", patched)

    @property
    def first_pass(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["suffix"].startswith("q")]

    @property
    def retries(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["suffix"].startswith("r")]


def knowledge_client(db_url: str, ref: str, rewrite: Any = None, **settings: Any) -> Any:
    routes = routes_for(ref, **({"knowledge_rewrite": rewrite} if rewrite is not None else {}))
    transport = RoutedTransport(routes)
    return make_client(db_url, transport, knowledge_agent_enabled=True, **settings), transport


def run_with(
    db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str, rewrite: Any, mode: str, **settings: Any
) -> tuple[dict[str, Any], Spy, RoutedTransport]:
    spy = Spy(mode)
    spy.install(monkeypatch)
    client, transport = knowledge_client(db_url, ref, rewrite, **settings)
    with client:
        run = get_run(client, analyse(client, ref)["run_id"])
    return run, spy, transport
