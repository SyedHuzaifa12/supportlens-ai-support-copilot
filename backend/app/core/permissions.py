"""The one permission matrix (docs/18 B-2, docs/21 section 3).

Every protected operation names a :class:`Permission`; a role grants a fixed set of them. Services
call :meth:`RequestContext.require` with the permission - they never compare role names themselves,
so the matrix below is the single place an authorization rule can change.

======================  ======  =====  =====  =====
permission              viewer  agent  admin  owner
======================  ======  =====  =====  =====
workspace.read            x       x      x      x
audit.read                x       x      x      x
usage.read                x       x      x      x
tickets.write                     x      x      x
analysis.run                      x      x      x
actions.decide                    x      x      x     (low / medium risk)
integrations.write_note           x      x      x     (D-3 internal note after review)
actions.decide_high                      x      x
knowledge.write                          x      x
integrations.manage                      x      x
members.manage                           x      x     (admins cannot touch owners)
organization.settings                    x      x
organization.export                      x      x
organization.delete                             x
billing.manage                                  x
======================  ======  =====  =====  =====

The legacy demo roles map onto this matrix: ``support_agent`` = agent, ``support_admin`` = admin.
Public demo visitors are read-only (``workspace.read`` + ``audit.read`` only).
"""

from __future__ import annotations

from enum import StrEnum

from app.core.enums import OrgRole, Role


class Permission(StrEnum):
    READ = "workspace.read"
    AUDIT_READ = "audit.read"
    USAGE_READ = "usage.read"
    TICKET_WRITE = "tickets.write"
    ANALYSIS_RUN = "analysis.run"
    ACTION_DECIDE = "actions.decide"
    INTEGRATION_WRITE_NOTE = "integrations.write_note"
    ACTION_DECIDE_HIGH = "actions.decide_high"
    KNOWLEDGE_WRITE = "knowledge.write"
    INTEGRATION_MANAGE = "integrations.manage"
    MEMBERS_MANAGE = "members.manage"
    ORG_SETTINGS = "organization.settings"
    ORG_EXPORT = "organization.export"
    ORG_DELETE = "organization.delete"
    BILLING_MANAGE = "billing.manage"


_VIEWER = frozenset({Permission.READ, Permission.AUDIT_READ, Permission.USAGE_READ})
_AGENT = _VIEWER | {
    Permission.TICKET_WRITE,
    Permission.ANALYSIS_RUN,
    Permission.ACTION_DECIDE,
    Permission.INTEGRATION_WRITE_NOTE,
}
_ADMIN = _AGENT | {
    Permission.ACTION_DECIDE_HIGH,
    Permission.KNOWLEDGE_WRITE,
    Permission.INTEGRATION_MANAGE,
    Permission.MEMBERS_MANAGE,
    Permission.ORG_SETTINGS,
    Permission.ORG_EXPORT,
}
_OWNER = _ADMIN | {Permission.ORG_DELETE, Permission.BILLING_MANAGE}

ROLE_PERMISSIONS: dict[OrgRole, frozenset[Permission]] = {
    OrgRole.VIEWER: frozenset(_VIEWER),
    OrgRole.AGENT: frozenset(_AGENT),
    OrgRole.ADMIN: frozenset(_ADMIN),
    OrgRole.OWNER: frozenset(_OWNER),
}

#: What a public demo visitor (anonymous or permanent, no membership) may do in the demo tenant.
DEMO_VISITOR_PERMISSIONS: frozenset[Permission] = frozenset(
    {Permission.READ, Permission.AUDIT_READ}
)

#: Legacy demo identity roles (``demo_users.role``) expressed as organization roles.
LEGACY_ROLE_MAP: dict[Role, OrgRole] = {
    Role.SUPPORT_AGENT: OrgRole.AGENT,
    Role.SUPPORT_ADMIN: OrgRole.ADMIN,
}

#: Roles whose holders the approval policy treats as ``support_admin`` (high-risk approvals).
_ADMIN_LIKE = frozenset({OrgRole.ADMIN, OrgRole.OWNER})


def permissions_for(role: OrgRole) -> frozenset[Permission]:
    return ROLE_PERMISSIONS[role]


def legacy_role_for(role: OrgRole) -> Role:
    """The approval-policy role (``app.safety.actions``) of an organization role."""
    return Role.SUPPORT_ADMIN if role in _ADMIN_LIKE else Role.SUPPORT_AGENT


#: Who may grant/hold which role. An admin manages agents and viewers (and other admins) but can
#: never create, change or remove an owner; only an owner can.
def can_assign(actor: OrgRole, target_role: OrgRole) -> bool:
    if actor is OrgRole.OWNER:
        return True
    if actor is OrgRole.ADMIN:
        return target_role is not OrgRole.OWNER
    return False
