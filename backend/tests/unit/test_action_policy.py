"""Action allowlist, parameter schemas, keys and the role policy (no database)."""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest

from app.core.enums import ActionType, Role
from app.core.exceptions import ActionNotAllowedError
from app.db.models import ProposedAction
from app.safety.actions import (
    ALLOWED_ACTION_TYPES,
    PARAMETER_MODELS,
    canonical_parameters,
    is_allowed,
    key_fingerprint,
    proposal_idempotency_key,
    required_approval_role,
    validate_action,
)
from app.schemas.actions import ActionDecisionRequest

TENANT, OTHER_TENANT, RUN = uuid.UUID(int=1), uuid.UUID(int=2), uuid.UUID(int=3)
RETRY: dict[str, Any] = {
    "customer_id": str(uuid.UUID(int=10)),
    "integration_id": str(uuid.UUID(int=11)),
    "reason": "Retry once after the cooldown",
}
ESCALATE: dict[str, Any] = {
    "ticket_id": str(uuid.UUID(int=12)),
    "analysis_run_id": str(RUN),
    "reason": "Needs a support lead",
}


def test_the_allowlist_is_exactly_the_two_simulated_actions() -> None:
    assert {"schedule_sync_retry", "create_escalation"} == ALLOWED_ACTION_TYPES
    assert set(PARAMETER_MODELS) == ALLOWED_ACTION_TYPES


def test_the_python_allowlist_matches_the_database_check_constraint() -> None:
    constraint = next(
        c
        for c in ProposedAction.__table__.constraints
        if getattr(c, "name", "") and "action_type" in c.name
    )
    in_database = set(re.findall(r"'([a-z_]+)'", str(constraint.sqltext)))
    assert in_database == ALLOWED_ACTION_TYPES == {a.value for a in ActionType}


@pytest.mark.parametrize(
    "name",
    [
        "issue_refund",
        "delete_account",
        "send_email",
        "run_sql",
        "",
        "SCHEDULE_SYNC_RETRY",
        "schedule_sync_retry; DROP",
    ],
)
def test_anything_off_the_allowlist_is_rejected(name: str) -> None:
    assert not is_allowed(name)
    with pytest.raises(ActionNotAllowedError):
        validate_action(name, RETRY)


def test_valid_parameters_validate_to_their_action_specific_model() -> None:
    assert (
        validate_action("schedule_sync_retry", RETRY).__class__.__name__
        == "ScheduleSyncRetryParams"
    )
    assert (
        validate_action("create_escalation", ESCALATE).__class__.__name__
        == "CreateEscalationParams"
    )


@pytest.mark.parametrize(
    ("action", "params"),
    [
        ("schedule_sync_retry", {**RETRY, "tenant_id": str(TENANT)}),  # untrusted tenant
        ("schedule_sync_retry", {**RETRY, "url": "https://evil.example"}),  # unknown field
        ("schedule_sync_retry", {**RETRY, "execute": True}),
        (
            "schedule_sync_retry",
            {
                "customer_id": "not-a-uuid",
                "integration_id": RETRY["integration_id"],
                "reason": "xxxxx",
            },
        ),
        ("schedule_sync_retry", {k: v for k, v in RETRY.items() if k != "integration_id"}),
        ("schedule_sync_retry", {**RETRY, "reason": "no"}),  # too short
        ("schedule_sync_retry", {**RETRY, "reason": "x" * 501}),  # too long
        ("create_escalation", {**ESCALATE, "role": "support_admin"}),
        ("create_escalation", RETRY),  # parameters of the other action
        ("schedule_sync_retry", ESCALATE),
    ],
)
def test_unsafe_or_malformed_parameters_are_rejected_without_echoing_values(
    action: str, params: dict[str, Any]
) -> None:
    with pytest.raises(ActionNotAllowedError) as exc:
        validate_action(action, params)
    message = str(exc.value)
    assert (
        "evil.example" not in message
        and str(TENANT) not in message
        and "support_admin" not in message
    )


def test_the_proposal_key_is_deterministic_and_scoped_by_tenant_and_run() -> None:
    p = validate_action("schedule_sync_retry", RETRY)
    k1 = proposal_idempotency_key(TENANT, RUN, "schedule_sync_retry", p)
    assert k1 == proposal_idempotency_key(TENANT, RUN, "schedule_sync_retry", p)
    assert k1 != proposal_idempotency_key(OTHER_TENANT, RUN, "schedule_sync_retry", p)
    assert k1 != proposal_idempotency_key(TENANT, uuid.UUID(int=99), "schedule_sync_retry", p)
    other = validate_action("schedule_sync_retry", {**RETRY, "reason": "A different reason"})
    assert k1 != proposal_idempotency_key(TENANT, RUN, "schedule_sync_retry", other)
    assert len(k1) <= 150  # fits the idempotency_key column


def test_the_proposal_key_ignores_parameter_order() -> None:
    a = validate_action("schedule_sync_retry", RETRY)
    b = validate_action("schedule_sync_retry", dict(reversed(list(RETRY.items()))))
    assert canonical_parameters(a) == canonical_parameters(b)
    assert proposal_idempotency_key(TENANT, RUN, "x", a) == proposal_idempotency_key(
        TENANT, RUN, "x", b
    )


def test_key_fingerprints_are_short_and_do_not_reveal_the_key() -> None:
    fp = key_fingerprint("client-key-0123456789")
    assert len(fp) == 16 and "client" not in fp and fp == key_fingerprint("client-key-0123456789")
    assert fp != key_fingerprint("client-key-0123456780")


@pytest.mark.parametrize(
    ("risk", "role"),
    [
        ("low", Role.SUPPORT_AGENT),
        ("MEDIUM", Role.SUPPORT_AGENT),
        ("high", Role.SUPPORT_ADMIN),
        ("unknown", Role.SUPPORT_ADMIN),  # unknown risk is treated as the strictest
        ("", Role.SUPPORT_ADMIN),
    ],
)
def test_approval_role_by_risk(risk: str, role: Role) -> None:
    assert required_approval_role(risk) is role


@pytest.mark.parametrize(
    "good",
    [
        {"decision": "approve", "reason": "Reviewed evidence"},
        {"decision": "reject", "reason": "Not needed", "idempotency_key": "client-key-0123456789"},
    ],
)
def test_decision_requests_accept_only_the_documented_fields(good: dict[str, Any]) -> None:
    assert ActionDecisionRequest.model_validate(good).decision == good["decision"]


@pytest.mark.parametrize(
    "bad",
    [
        {"decision": "approve"},  # no reason
        {"decision": "approve", "reason": "ok"},  # reason too short
        {"decision": "maybe", "reason": "Reviewed evidence"},
        {"decision": "approve", "reason": "Reviewed evidence", "approved": True},
        {"decision": "approve", "reason": "Reviewed evidence", "tenant_id": str(TENANT)},
        {"decision": "approve", "reason": "Reviewed evidence", "role": "support_admin"},
        {"decision": "approve", "reason": "Reviewed evidence", "executed": True},
        {"decision": "approve", "reason": "Reviewed evidence", "idempotency_key": "short"},
        {
            "decision": "approve",
            "reason": "Reviewed evidence",
            "idempotency_key": "has space in key!",
        },
    ],
)
def test_decision_requests_reject_everything_else(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - pydantic ValidationError is a ValueError
        ActionDecisionRequest.model_validate(bad)
