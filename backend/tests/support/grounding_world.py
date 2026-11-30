"""Real-data fixtures for grounding verification (FOR TESTS ONLY): a ``World`` of Northstar's
NS-1001 records, builders for diagnoses that cite them, and a wrapper that lets a scenario
responder misbehave."""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.evidence import EvidenceRegistry
from app.rag.citations import make_citation_id
from app.safety.grounding import EvidenceVerificationService, GroundingInput
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    ResolutionDraft,
    TicketClassification,
)
from app.services.customer_context_service import CustomerContextService
from tests.support.action_helpers import sql
from tests.support.groq_mock import chat_completion
from tests.support.workflow_helpers import NOW, ticket_id


class World:
    """Real Northstar NS-1001 data plus helpers to build verification inputs."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.engine = create_engine(url)
        self.factory = sessionmaker(self.engine, expire_on_commit=False)
        with self.factory() as session:
            self.tenant = sql(url, "SELECT id FROM tenants WHERE slug = 'tenant_northstar'")[0][0]
            tid = uuid.UUID(ticket_id("NS-1001"))
            service = CustomerContextService(session)
            self.ticket = service.ticket_snapshot(self.tenant, tid)
            assert self.ticket is not None
            self.ctx = service.assemble(self.tenant, self.ticket, "crm_sync", NOW)
        self.run_id = uuid.uuid4()
        self.service = EvidenceVerificationService(self.factory)

    def chunk(self, source_id: str) -> KnowledgeCitation:
        row = sql(
            self.url,
            "SELECT c.id, d.id, d.title, d.document_type, d.integration_key FROM document_chunks c "
            "JOIN knowledge_documents d ON d.id = c.document_id WHERE d.source_id = :s "
            "ORDER BY c.chunk_index LIMIT 1",
            s=source_id,
        )[0]
        return KnowledgeCitation(
            evidence_id=make_citation_id(row[0]),
            chunk_id=row[0],
            document_id=row[1],
            source_id=source_id,
            document_title=row[2],
            document_type=row[3],
            integration_key=row[4],
            final_rank=1,
            score=5.0,
            score_kind="cross_encoder",
            excerpt="excerpt",
        )

    def inputs(
        self,
        diagnosis: DiagnosisResult,
        resolution: ResolutionDraft | None = None,
        citations: list[KnowledgeCitation] | None = None,
        ctx: Any = None,
        category: str = "AUTHENTICATION",
    ) -> GroundingInput:
        return GroundingInput(
            tenant_id=self.tenant,
            run_id=self.run_id,
            ticket=self.ticket,  # type: ignore[arg-type]
            classification=TicketClassification(
                issue_category=category, integration_key="crm_sync"
            ),  # type: ignore[arg-type]
            ctx=ctx or self.ctx,
            citations=citations or [],
            diagnosis=diagnosis,
            resolution=resolution,
            now=NOW,
        )

    def ids(self, prefix: str) -> list[str]:
        return [
            i
            for i in EvidenceRegistry.build(self.ticket, self.ctx, []).ids()
            if i.startswith(prefix)
        ]  # type: ignore[arg-type]


def diag_citing(w: World, evidence: list[str], **kw: Any) -> DiagnosisResult:
    base: dict[str, Any] = {
        "status": "DIAGNOSED",
        "summary": "The OAuth credential is expired and must be reauthorised.",
        "hypotheses": [
            {
                "title": "Expired OAuth credential",
                "explanation": "Token refresh returns invalid_grant and the connector is auth_expired.",
                "confidence": "HIGH",
                "evidence_ids": evidence,
            }
        ],
        "confirmed_facts": [
            {"statement": "The connector is auth_expired.", "evidence_ids": w.ids("connector:")}
        ],
        "overall_confidence": "HIGH",
        "confidence_rationale": "Records and documentation agree.",
    }
    return DiagnosisResult(**(base | kw))


def codes(outcome: Any) -> set[str]:
    return {i.code for i in outcome.verification.issues}


def tamper(step: Any, mutate: Any) -> Any:
    """Wrap a scenario responder: parse its JSON reply, let ``mutate`` change it, re-wrap."""

    def respond(body: dict[str, Any]) -> Any:
        reply = step(body)
        content = json.loads(reply.json()["choices"][0]["message"]["content"])
        mutate(content)
        return chat_completion(content)

    return respond
