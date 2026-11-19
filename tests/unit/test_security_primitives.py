"""RequestContext role semantics and repository base-class guard rails (no database)."""

from __future__ import annotations

import uuid
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest

from app.core.enums import Role
from app.core.exceptions import ForbiddenError, TenantMismatchError
from app.core.security import RequestContext
from app.db.models import Ticket
from app.db.repositories.base import TenantScopedRepository
from app.db.repositories.tickets import TicketRepository


def ctx(role: Role) -> RequestContext:
    return RequestContext(
        user_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        tenant_slug="t",
        role=role,
        email="u@x.example",
    )


def test_agent_can_do_agent_things_but_not_admin_things() -> None:
    agent = ctx(Role.SUPPORT_AGENT)
    agent.require_role(Role.SUPPORT_AGENT)
    with pytest.raises(ForbiddenError):
        agent.require_role(Role.SUPPORT_ADMIN)


def test_admin_inherits_agent_capabilities() -> None:
    admin = ctx(Role.SUPPORT_ADMIN)
    admin.require_role(Role.SUPPORT_ADMIN)
    admin.require_role(Role.SUPPORT_AGENT)


def test_request_context_is_immutable() -> None:
    c = ctx(Role.SUPPORT_AGENT)
    with pytest.raises(FrozenInstanceError):
        c.tenant_id = uuid.uuid4()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        c.role = Role.SUPPORT_ADMIN  # type: ignore[misc]


def test_repository_requires_uuid_tenant_not_string() -> None:
    with pytest.raises(TypeError, match="uuid.UUID"):
        TicketRepository(MagicMock(), "tenant_northstar")  # type: ignore[arg-type]


def test_every_scoped_select_carries_the_tenant_predicate() -> None:
    tenant = uuid.uuid4()
    repo = TicketRepository(MagicMock(), tenant)
    sql = str(repo._select().compile(compile_kwargs={"literal_binds": True}))
    assert "tickets.tenant_id" in sql
    assert str(tenant).replace("-", "") in sql.replace("-", "")


def test_add_rejects_entity_from_another_tenant() -> None:
    mine, theirs = uuid.uuid4(), uuid.uuid4()
    session = MagicMock()
    repo = TicketRepository(session, mine)
    foreign = Ticket(tenant_id=theirs)
    with pytest.raises(TenantMismatchError):
        repo.add(foreign)
    session.add.assert_not_called()


def test_add_stamps_tenant_when_unset_and_accepts_matching_tenant() -> None:
    mine = uuid.uuid4()
    session = MagicMock()
    repo = TicketRepository(session, mine)
    unset = Ticket()
    repo.add(unset)
    assert unset.tenant_id == mine
    ok = Ticket(tenant_id=mine)
    repo.add(ok)
    assert session.add.call_count == 2


def test_all_scoped_repositories_target_models_with_a_tenant_column() -> None:
    import app.db.repositories  # noqa: F401  (imports every module)

    def subclasses(cls: type) -> list[type]:
        out: list[type] = []
        for sub in cls.__subclasses__():
            out.append(sub)
            out.extend(subclasses(sub))
        return out

    found = subclasses(TenantScopedRepository)
    assert len(found) >= 8
    for repo_cls in found:
        assert hasattr(repo_cls.model, "tenant_id"), repo_cls.__name__
