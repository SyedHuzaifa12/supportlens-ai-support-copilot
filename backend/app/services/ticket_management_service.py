"""Customer-owned tickets, customers and conversations (docs/18 C-1).

Writes need ``tickets.write`` and run in the caller's organization only (tenant from the context;
a ``tenant_id`` in a body is a 422). CSV import is all-or-nothing: the whole file is validated first
and nothing is written if any row is invalid, the file is too large, or it has too many rows.
Ticket and message bodies are never logged.
"""

from __future__ import annotations

import csv
import io
import re
import secrets
import uuid
from datetime import UTC, datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import CustomerStatus, MessageAuthor, TicketPriority, TicketSource, TicketStatus
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitedError,
    TicketNotFoundError,
    UploadRejectedError,
)
from app.core.permissions import Permission
from app.core.rate_limit import RateLimiter
from app.core.security import RequestContext
from app.db.models import Customer, Ticket, TicketMessage
from app.db.repositories import AnalysisRunRepository, CustomerRepository, TicketRepository
from app.db.repositories.saas import BackgroundJobRepository, TicketMessageRepository
from app.schemas.saas import (
    CreateCustomerRequest,
    CreateMessageRequest,
    CreateTicketRequest,
    CustomerListResponse,
    CustomerView,
    ImportResult,
    ImportRowError,
    TicketCreatedResponse,
    TicketMessagesResponse,
    TicketMessageView,
    UpdateTicketRequest,
)
from app.services.audit_service import AuditEventType, AuditService

MAX_IMPORT_BYTES = 1_000_000
MAX_IMPORT_ROWS = 500
IMPORT_COLUMNS = ("ticket_ref", "customer_ref", "customer_name", "subject", "message", "priority")
_REF = re.compile(r"^[A-Za-z0-9._:-]{1,100}$")
_TICKET_REF = re.compile(r"^[A-Za-z0-9._-]{1,40}$")


def customer_view(c: Customer) -> CustomerView:
    return CustomerView(
        id=c.id,
        external_ref=c.external_ref,
        name=c.name,
        plan=c.plan,
        product_version=c.product_version,
        status=c.status,
        created_at=c.created_at,
    )


def message_view(m: TicketMessage) -> TicketMessageView:
    return TicketMessageView(
        id=m.id,
        author_type=m.author_type,
        author_name=m.author_name,
        body=m.body,
        is_internal=m.is_internal,
        created_at=m.created_at,
    )


class TicketManagementService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        ctx: RequestContext,
        write_limiter: RateLimiter | None = None,
    ) -> None:
        self._factory = session_factory
        self._ctx = ctx
        self._limiter = write_limiter

    def _require_write(self) -> None:
        self._ctx.require_write()
        self._ctx.require(Permission.TICKET_WRITE)
        if self._limiter is not None:
            retry = self._limiter.hit(f"write:{self._ctx.tenant_id}")
            if retry is not None:
                raise RateLimitedError(
                    "Too many changes. Retry shortly.", retry_after_seconds=retry
                )

    # ---------------------------------------------------------------- customers
    def list_customers(self, limit: int = 200, offset: int = 0) -> CustomerListResponse:
        self._ctx.require(Permission.READ)
        with self._factory() as session:
            rows = CustomerRepository(session, self._ctx.tenant_id).list(limit=limit, offset=offset)
            return CustomerListResponse(items=[customer_view(c) for c in rows])

    def create_customer(self, body: CreateCustomerRequest) -> CustomerView:
        self._require_write()
        with self._factory() as session, session.begin():
            repo = CustomerRepository(session, self._ctx.tenant_id)
            if repo.get_by_external_ref(body.external_ref) is not None:
                raise ConflictError("A customer with this reference already exists.")
            customer = Customer(
                id=uuid.uuid4(),
                tenant_id=self._ctx.tenant_id,
                external_ref=body.external_ref,
                name=body.name,
                plan=body.plan,
                product_version=body.product_version,
                status=body.status,
            )
            repo.add(customer)
            session.flush()
            return customer_view(customer)

    # ---------------------------------------------------------------- tickets
    def create_ticket(self, body: CreateTicketRequest) -> TicketCreatedResponse:
        self._require_write()
        tenant = self._ctx.tenant_id
        with self._factory() as session, session.begin():
            customer = self._resolve_customer(
                session, body.customer_id, body.customer_external_ref, body.customer_name
            )
            tickets = TicketRepository(session, tenant)
            ref = body.ticket_ref or f"T-{secrets.token_hex(4).upper()}"
            if tickets.get_by_ref(ref) is not None:
                raise ConflictError("A ticket with this reference already exists.")
            ticket = Ticket(
                id=uuid.uuid4(),
                tenant_id=tenant,
                customer_id=customer.id,
                ticket_ref=ref,
                subject=body.subject,
                message=body.message,
                integration_key=body.integration_key,
                priority=body.priority.value,
                status=TicketStatus.OPEN.value,
                created_at=datetime.now(UTC),
                source=TicketSource.MANUAL.value,
            )
            tickets.add(ticket)
            session.flush()
            AuditService(session, tenant).append(
                AuditEventType.TICKET_CREATED,
                actor_user_id=self._ctx.user_id,
                payload={"ticket_id": str(ticket.id), "source": "manual"},
            )
            return TicketCreatedResponse(id=ticket.id, ticket_ref=ref, customer_id=customer.id)

    def _resolve_customer(
        self,
        session: Session,
        customer_id: uuid.UUID | None,
        external_ref: str | None,
        name: str | None,
    ) -> Customer:
        repo = CustomerRepository(session, self._ctx.tenant_id)
        if customer_id is not None:
            found = repo.get(customer_id)
            if found is None:
                raise NotFoundError("Customer not found.")  # another tenant's id looks the same
            return found
        if not external_ref:
            raise UploadRejectedError("Give customer_id or customer_external_ref.")
        found = repo.get_by_external_ref(external_ref)
        if found is not None:
            return found
        customer = Customer(
            id=uuid.uuid4(),
            tenant_id=self._ctx.tenant_id,
            external_ref=external_ref,
            name=(name or external_ref)[:200],
            plan="standard",
            status=CustomerStatus.ACTIVE.value,
        )
        repo.add(customer)
        session.flush()
        return customer

    def update_ticket(
        self, ticket_id: uuid.UUID, body: UpdateTicketRequest
    ) -> TicketCreatedResponse:
        self._require_write()
        with self._factory() as session, session.begin():
            ticket = TicketRepository(session, self._ctx.tenant_id).get(ticket_id)
            if ticket is None:
                raise TicketNotFoundError()
            changes: dict[str, str] = {}
            if body.status is not None and body.status.value != ticket.status:
                ticket.status = body.status.value
                changes["status"] = body.status.value
            if body.priority is not None and body.priority.value != ticket.priority:
                ticket.priority = body.priority.value
                changes["priority"] = body.priority.value
            if changes:
                ticket.updated_at = datetime.now(UTC)
                AuditService(session, self._ctx.tenant_id).append(
                    AuditEventType.TICKET_UPDATED,
                    actor_user_id=self._ctx.user_id,
                    payload={"ticket_id": str(ticket.id), **changes},
                )
            return TicketCreatedResponse(
                id=ticket.id, ticket_ref=ticket.ticket_ref, customer_id=ticket.customer_id
            )

    def delete_ticket(self, ticket_id: uuid.UUID) -> None:
        """Only a ticket without analysis history can be deleted (its runs and their append-only
        audit trail must stay intact); erase everything with organization deletion instead."""
        self._require_write()
        tenant = self._ctx.tenant_id
        with self._factory() as session, session.begin():
            ticket = TicketRepository(session, tenant).get(ticket_id)
            if ticket is None:
                raise TicketNotFoundError()
            if AnalysisRunRepository(session, tenant).list_for_ticket(ticket_id, limit=1):
                raise ConflictError(
                    "This ticket has analysis history and cannot be deleted. Resolve it instead."
                )
            if BackgroundJobRepository(session, tenant).active_analysis_for_ticket(ticket_id):
                raise ConflictError("An analysis of this ticket is queued.")
            session.delete(ticket)  # messages cascade
            session.flush()
            AuditService(session, tenant).append(
                AuditEventType.TICKET_DELETED,
                actor_user_id=self._ctx.user_id,
                payload={"ticket_id": str(ticket_id)},
            )

    # ---------------------------------------------------------------- CSV import
    def import_csv(self, data: bytes) -> ImportResult:
        self._require_write()
        if len(data) > MAX_IMPORT_BYTES:
            raise PayloadTooLargeError(f"CSV imports are limited to {MAX_IMPORT_BYTES} bytes.")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise UploadRejectedError("The CSV file must be UTF-8 encoded.") from None
        if "\x00" in text:
            raise UploadRejectedError("The CSV file contains binary data.")
        reader = csv.DictReader(io.StringIO(text))
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in ("customer_ref", "subject", "message") if c not in header]
        unknown = [c for c in header if c not in IMPORT_COLUMNS]
        if missing or unknown:
            raise UploadRejectedError(
                "CSV columns must be: "
                + ", ".join(IMPORT_COLUMNS)
                + (f" (missing: {', '.join(missing)})" if missing else "")
                + (f" (unknown: {', '.join(unknown)})" if unknown else "")
            )
        rows: list[dict[str, str]] = []
        errors: list[ImportRowError] = []
        refs: set[str] = set()
        for index, raw in enumerate(reader, start=2):  # row 1 is the header
            if len(rows) + len(errors) >= MAX_IMPORT_ROWS:
                raise UploadRejectedError(f"CSV imports are limited to {MAX_IMPORT_ROWS} rows.")
            if None in raw:  # more cells than columns
                errors.append(ImportRowError(row=index, message="too many columns"))
                continue
            row = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            problem = self._row_problem(row, refs)
            if problem:
                errors.append(ImportRowError(row=index, field=problem[0], message=problem[1]))
                continue
            if row.get("ticket_ref"):
                refs.add(row["ticket_ref"])
            rows.append(row)
        if errors:
            return ImportResult(imported=0, customers_created=0, errors=errors[:50])
        if not rows:
            raise UploadRejectedError("The CSV file has no rows.")
        tenant = self._ctx.tenant_id
        created_customers = 0
        try:
            with self._factory() as session, session.begin():
                customers = CustomerRepository(session, tenant)
                tickets = TicketRepository(session, tenant)
                for row in rows:
                    ref = row.get("ticket_ref") or f"T-{secrets.token_hex(4).upper()}"
                    if tickets.get_by_ref(ref) is not None:
                        raise ConflictError(
                            f"Ticket reference {ref} already exists; nothing imported."
                        )
                    customer = customers.get_by_external_ref(row["customer_ref"])
                    if customer is None:
                        customer = Customer(
                            id=uuid.uuid4(),
                            tenant_id=tenant,
                            external_ref=row["customer_ref"],
                            name=(row.get("customer_name") or row["customer_ref"])[:200],
                            plan="standard",
                            status=CustomerStatus.ACTIVE.value,
                        )
                        customers.add(customer)
                        session.flush()
                        created_customers += 1
                    tickets.add(
                        Ticket(
                            id=uuid.uuid4(),
                            tenant_id=tenant,
                            customer_id=customer.id,
                            ticket_ref=ref,
                            subject=row["subject"],
                            message=row["message"],
                            priority=(row.get("priority") or "normal").lower(),
                            status=TicketStatus.OPEN.value,
                            created_at=datetime.now(UTC),
                            source=TicketSource.CSV.value,
                        )
                    )
                    session.flush()
                AuditService(session, tenant).append(
                    AuditEventType.TICKETS_IMPORTED,
                    actor_user_id=self._ctx.user_id,
                    payload={"rows": len(rows), "customers_created": created_customers},
                )
        except IntegrityError:
            raise ConflictError(
                "The import conflicts with existing data; nothing was imported."
            ) from None
        return ImportResult(imported=len(rows), customers_created=created_customers)

    @staticmethod
    def _row_problem(row: dict[str, str], refs: set[str]) -> tuple[str, str] | None:
        if not _REF.match(row.get("customer_ref", "")):
            return "customer_ref", "required; letters, digits, . _ : - (max 100)"
        ref = row.get("ticket_ref", "")
        if ref and not _TICKET_REF.match(ref):
            return "ticket_ref", "letters, digits, . _ - (max 40)"
        if ref and ref in refs:
            return "ticket_ref", "duplicate within the file"
        if not 3 <= len(row.get("subject", "")) <= 250:
            return "subject", "3 to 250 characters"
        if not 3 <= len(row.get("message", "")) <= 20_000:
            return "message", "3 to 20000 characters"
        if len(row.get("customer_name", "")) > 200:
            return "customer_name", "at most 200 characters"
        priority = (row.get("priority") or "normal").lower()
        if priority not in {p.value for p in TicketPriority}:
            return "priority", "one of low, normal, high, urgent"
        return None

    # ---------------------------------------------------------------- conversation
    def list_messages(self, ticket_id: uuid.UUID) -> TicketMessagesResponse:
        self._ctx.require(Permission.READ)
        with self._factory() as session:
            if TicketRepository(session, self._ctx.tenant_id).get(ticket_id) is None:
                raise TicketNotFoundError()
            rows = TicketMessageRepository(session, self._ctx.tenant_id).list_for_ticket(ticket_id)
            return TicketMessagesResponse(
                ticket_id=ticket_id, messages=[message_view(m) for m in rows]
            )

    def add_message(self, ticket_id: uuid.UUID, body: CreateMessageRequest) -> TicketMessageView:
        self._require_write()
        with self._factory() as session, session.begin():
            if TicketRepository(session, self._ctx.tenant_id).get(ticket_id) is None:
                raise TicketNotFoundError()
            message = TicketMessage(
                id=uuid.uuid4(),
                tenant_id=self._ctx.tenant_id,
                ticket_id=ticket_id,
                author_type=MessageAuthor(body.author_type).value,
                author_name=None,
                body=body.body,
                is_internal=body.is_internal,
            )
            TicketMessageRepository(session, self._ctx.tenant_id).add(message)
            session.flush()
            return message_view(message)
