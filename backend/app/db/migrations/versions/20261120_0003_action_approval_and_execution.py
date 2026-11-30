"""action approval, execution state and simulated-effect uniqueness

Day 4 persists proposed actions and lets a human approve or reject them. Adds to
``proposed_actions``:

* ``verification``            grounding-verification snapshot for the action
* ``decision``                approve | reject (NULL while pending)
* ``decided_by`` / ``decided_at`` / ``decision_reason`` / ``decision_idempotency_key``
* ``executed_at`` / ``execution_result``   outcome of the *simulated* execution

and constraints so the state machine and the idempotency guarantees live in the database, not
only in Python:

* ``decision_matches_status``  pending <-> no decision; rejected <-> reject; approved/executed/
  failed <-> approve
* ``decision_has_actor_and_time`` a decision always records who and when
* ``uq_sync_events_retry_scheduled_action`` at most one simulated ``retry_scheduled`` event per
  action (a duplicate approval cannot append a second one)

Existing rows (none are written before Day 4) are all ``pending`` with no decision, which
satisfies every constraint. Downgrade removes exactly what this migration added.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-20
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHECKS = {
    "decision": "decision IS NULL OR decision IN ('approve', 'reject')",
    "decision_matches_status": (
        "(approval_status = 'pending' AND decision IS NULL)"
        " OR (approval_status = 'rejected' AND decision IS NOT NULL AND decision = 'reject')"
        " OR (approval_status IN ('approved', 'executed', 'failed')"
        " AND decision IS NOT NULL AND decision = 'approve')"
    ),
    "decision_has_actor_and_time": (
        "(decision IS NULL) = (decided_by IS NULL) AND (decision IS NULL) = (decided_at IS NULL)"
    ),
    "executed_at_only_after_execution": (
        "executed_at IS NULL OR approval_status IN ('executed', 'failed')"
    ),
}


def upgrade() -> None:
    op.add_column("proposed_actions", sa.Column("verification", postgresql.JSONB(), nullable=True))
    op.add_column("proposed_actions", sa.Column("decision", sa.String(length=10), nullable=True))
    op.add_column("proposed_actions", sa.Column("decided_by", sa.Uuid(), nullable=True))
    op.add_column(
        "proposed_actions", sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("proposed_actions", sa.Column("decision_reason", sa.Text(), nullable=True))
    op.add_column(
        "proposed_actions",
        sa.Column("decision_idempotency_key", sa.String(length=120), nullable=True),
    )
    op.add_column(
        "proposed_actions", sa.Column("executed_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "proposed_actions", sa.Column("execution_result", postgresql.JSONB(), nullable=True)
    )
    op.create_foreign_key(
        op.f("fk_proposed_actions_decided_by_demo_users"),
        "proposed_actions",
        "demo_users",
        ["decided_by"],
        ["id"],
    )
    for name, expression in _CHECKS.items():
        op.create_check_constraint(
            op.f(f"ck_proposed_actions_{name}"), "proposed_actions", expression
        )
    op.create_index(
        "uq_sync_events_retry_scheduled_action",
        "sync_events",
        [sa.text("(metadata ->> 'action_id')")],
        unique=True,
        postgresql_where=sa.text("event_type = 'retry_scheduled'"),
    )


def downgrade() -> None:
    op.drop_index("uq_sync_events_retry_scheduled_action", table_name="sync_events")
    for name in reversed(list(_CHECKS)):
        op.drop_constraint(op.f(f"ck_proposed_actions_{name}"), "proposed_actions", type_="check")
    op.drop_constraint(
        op.f("fk_proposed_actions_decided_by_demo_users"), "proposed_actions", type_="foreignkey"
    )
    for column in (
        "execution_result",
        "executed_at",
        "decision_idempotency_key",
        "decision_reason",
        "decided_at",
        "decided_by",
        "decision",
        "verification",
    ):
        op.drop_column("proposed_actions", column)
