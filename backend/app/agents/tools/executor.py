"""Validated, scoped, bounded, traced execution of one tool call.

Order of checks for every model-requested call (any failure is *recorded*, never raised):

1. the tool must be in the fixed registry: otherwise ``BLOCKED UNKNOWN_TOOL``;
2. the arguments must be a small JSON object: otherwise ``BLOCKED INVALID_ARGUMENTS_JSON``;
3. no argument may name a trusted scope field (tenant, customer...): otherwise
   ``BLOCKED FORBIDDEN_ARGUMENT``;
4. strict schema validation with unknown fields rejected: otherwise
   ``BLOCKED UNKNOWN_ARGUMENT`` or ``BLOCKED INVALID_ARGUMENT``;
5. numeric ranges are clamped (and the trace says so);
6. an identical earlier call is ``SKIPPED DUPLICATE_CALL``;
7. an integration tool without an integration in scope is ``SKIPPED NO_INTEGRATION_SCOPE``;
8. the handler runs on a short-lived read session with a statement timeout: a failure there is
   ``FAILED TOOL_TIMEOUT`` or ``FAILED TOOL_ERROR``.

What goes back to the model is a compact JSON document built from typed results, masked by the
redactor, HTML-escaped and size-capped by dropping whole records. Stack traces, SQL and exception
text never leave this module. The trace stores effective argument values only (or, for a blocked
call, the rejected argument *names*), never raw argument text and never a result body.
"""

from __future__ import annotations

import html
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.agents.tools.context import ToolContext, ToolLimits
from app.agents.tools.contracts import FORBIDDEN_ARGUMENT_NAMES, ToolPayload
from app.agents.tools.registry import TOOLS, ToolSpec
from app.core.logging import get_logger
from app.db.session import limit_statement_time
from app.safety.redaction import get_redactor
from app.schemas.agentic import ExecutionMode, ToolCallTrace, ToolStatus
from app.services.customer_context_service import CustomerContextService

log = get_logger(__name__)

MAX_ARGUMENT_CHARS = 2000
_NAME_CLEAN = re.compile(r"[^a-z_]")
_ID_CLEAN = re.compile(r"[^A-Za-z0-9_-]")
_EMPTY_OK = '{"status":"ok","data":{},"truncated":true}'


@dataclass(slots=True)
class ToolOutcome:
    trace: ToolCallTrace
    model_content: str  # the tool message handed back to the model
    payload: ToolPayload | None = None  # only for SUCCEEDED calls


def _safe_call_id(call_id: str, fallback: str) -> str:
    return _ID_CLEAN.sub("", str(call_id))[:64] or fallback


def _safe_names(names: list[str]) -> list[str]:
    out: list[str] = []
    for raw in names:
        cleaned = _NAME_CLEAN.sub("", str(raw).lower())[:30] or "unknown"
        if cleaned not in out:
            out.append(cleaned)
        if len(out) == 5:
            break
    return out


def _is_timeout(exc: SQLAlchemyError) -> bool:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "sqlstate", None) == "57014" or type(orig).__name__ == "QueryCanceled"


def _escape(value: Any) -> Any:
    if isinstance(value, str):
        return html.escape(value, quote=True)
    if isinstance(value, list):
        return [_escape(v) for v in value]
    if isinstance(value, dict):
        return {k: _escape(v) for k, v in value.items()}
    return value


def _dump(data: dict[str, Any], truncated: bool) -> str:
    body = {"status": "ok", "data": data, "truncated": truncated}
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False)


def fit_to_limit(data: dict[str, Any], limit: int) -> tuple[str, bool]:
    """Serialise ``data`` within ``limit`` characters by dropping whole trailing records."""
    text_out = _dump(data, False)
    if len(text_out) <= limit:
        return text_out, False
    list_keys = [k for k, v in data.items() if isinstance(v, list)]
    while len(text_out) > limit and any(data[k] for k in list_keys):
        key = max(list_keys, key=lambda k: len(data[k]))
        data[key] = data[key][:-1]
        text_out = _dump(data, True)
    if len(text_out) > limit:  # still too long: shorten the free text of what is left
        for k in list_keys:
            for item in data[k]:
                if isinstance(item, dict) and isinstance(item.get("message"), str):
                    item["message"] = item["message"][:80]
        text_out = _dump(data, True)
    return (text_out if len(text_out) <= limit else _EMPTY_OK), True


class ToolExecutor:
    """One instance per run: it remembers the calls it has seen so a repeat can be skipped."""

    def __init__(self, session_factory: sessionmaker[Session], limits: ToolLimits) -> None:
        self._session_factory = session_factory
        self._limits = limits
        self._seen: set[str] = set()

    # ------------------------------------------------------------------------------------------
    # model-requested calls
    # ------------------------------------------------------------------------------------------
    def execute(
        self,
        ctx: ToolContext,
        name: object,
        raw_arguments: object,
        *,
        round_index: int,
        call_id: str,
        mode: ExecutionMode = ExecutionMode.MODEL_SELECTED,
    ) -> ToolOutcome:
        started = time.perf_counter()
        cid = _safe_call_id(call_id, f"call-{round_index}")
        spec = TOOLS.get(name) if isinstance(name, str) else None
        tool = spec.name if spec else "invalid_name"

        def blocked(reason: str, names: list[str] | None = None) -> ToolOutcome:
            return self._outcome(
                started, cid, tool, round_index, mode, ToolStatus.BLOCKED, reason,
                rejected=_safe_names(names or []),
            )  # fmt: skip

        if spec is None:
            return blocked("UNKNOWN_TOOL")
        if not isinstance(raw_arguments, str) or len(raw_arguments) > MAX_ARGUMENT_CHARS:
            return blocked("INVALID_ARGUMENTS_JSON")
        try:
            data = json.loads(raw_arguments or "{}")
        except (ValueError, RecursionError):
            # RecursionError is not a ValueError: 2,000 characters of "[" nest deeper than Python
            # allows
            return blocked("INVALID_ARGUMENTS_JSON")
        if not isinstance(data, dict):
            return blocked("INVALID_ARGUMENTS_JSON")
        scope_keys = [
            k for k in data if isinstance(k, str) and k.lower() in FORBIDDEN_ARGUMENT_NAMES
        ]
        if scope_keys:
            return blocked("FORBIDDEN_ARGUMENT", scope_keys)
        return self._validated(ctx, spec, data, started, cid, round_index, mode, blocked)

    def skip(
        self, name: object, *, round_index: int, call_id: str, reason: str,
        mode: ExecutionMode = ExecutionMode.MODEL_SELECTED,
    ) -> ToolOutcome:  # fmt: skip
        """Record a call that is deliberately not executed (call cap, token budget...)."""
        tool = name if isinstance(name, str) and name in TOOLS else "invalid_name"
        return self._outcome(
            time.perf_counter(), _safe_call_id(call_id, f"call-{round_index}"), tool,
            round_index, mode, ToolStatus.SKIPPED, reason,
        )  # fmt: skip

    # ------------------------------------------------------------------------------------------
    # deterministic calls (evidence floor): trusted arguments, no model involved
    # ------------------------------------------------------------------------------------------
    def execute_trusted(
        self, ctx: ToolContext, name: str, arguments: dict[str, Any], *, call_id: str,
        mode: ExecutionMode,
    ) -> ToolOutcome:  # fmt: skip
        started = time.perf_counter()
        spec = TOOLS[name]
        return self._validated(
            ctx, spec, arguments, started, call_id, 0, mode,
            lambda reason, names=None: self._outcome(
                started, call_id, spec.name, 0, mode, ToolStatus.BLOCKED, reason
            ),
            dedupe=False,
        )  # fmt: skip

    # ------------------------------------------------------------------------------------------
    def _validated(
        self, ctx: ToolContext, spec: ToolSpec, data: dict[str, Any], started: float, cid: str,
        round_index: int, mode: ExecutionMode, blocked: Any, *, dedupe: bool = True,
    ) -> ToolOutcome:  # fmt: skip
        try:
            args = spec.args_model.model_validate(data)
        except ValidationError as exc:
            errors = exc.errors()
            names = [str(e["loc"][0]) if e["loc"] else "unknown" for e in errors]
            reason = (
                "UNKNOWN_ARGUMENT"
                if all(e["type"] == "extra_forbidden" for e in errors)
                else "INVALID_ARGUMENT"
            )
            return blocked(reason, names)

        clamped = False
        for field_name, (lo, hi) in spec.clamps.items():
            value = getattr(args, field_name, None)
            if value is not None and not lo <= value <= hi:
                args = args.model_copy(update={field_name: min(max(value, lo), hi)})
                clamped = True
        summary = {k: v for k, v in args.model_dump().items() if v is not None}

        if dedupe:
            fingerprint = spec.name + json.dumps(summary, sort_keys=True, default=str)
            if fingerprint in self._seen:
                return self._outcome(
                    started, cid, spec.name, round_index, mode, ToolStatus.SKIPPED,
                    "DUPLICATE_CALL", summary=summary, clamped=clamped,
                )  # fmt: skip
            self._seen.add(fingerprint)
        if spec.requires_integration and ctx.integration_key is None:
            return self._outcome(
                started, cid, spec.name, round_index, mode, ToolStatus.SKIPPED,
                "NO_INTEGRATION_SCOPE", summary=summary, clamped=clamped,
            )  # fmt: skip

        payload, failure = self._invoke(spec, ctx, args)
        if payload is None:
            return self._outcome(
                started, cid, spec.name, round_index, mode, ToolStatus.FAILED,
                failure or "TOOL_ERROR", summary=summary, clamped=clamped,
            )  # fmt: skip
        return self._outcome(
            started, cid, spec.name, round_index, mode, ToolStatus.SUCCEEDED, None,
            summary=summary, clamped=clamped, payload=payload,
        )  # fmt: skip

    def _invoke(
        self, spec: ToolSpec, ctx: ToolContext, args: BaseModel
    ) -> tuple[ToolPayload | None, str | None]:
        """Run the handler on its own read session; one retry for a transient database error."""
        failure = "TOOL_ERROR"
        for _attempt in (1, 2):
            try:
                with self._session_factory() as session:
                    limit_statement_time(session, self._limits.tool_timeout_seconds * 1000)
                    return spec.handler(ctx, args, CustomerContextService(session)), None
            except SQLAlchemyError as exc:
                if _is_timeout(exc):
                    log.warning("evidence_tool_timeout", tool=spec.name)
                    return None, "TOOL_TIMEOUT"
                log.warning(
                    "evidence_tool_db_error", tool=spec.name, error_class=type(exc).__name__
                )
            except ValueError:
                return None, "TOOL_ERROR"
        return None, failure

    # ------------------------------------------------------------------------------------------
    def _outcome(
        self, started: float, cid: str, tool: str, round_index: int, mode: ExecutionMode,
        status: ToolStatus, reason: str | None, *, summary: dict[str, Any] | None = None,
        clamped: bool = False, rejected: list[str] | None = None,
        payload: ToolPayload | None = None,
    ) -> ToolOutcome:  # fmt: skip
        duration = round((time.perf_counter() - started) * 1000, 2)
        trace = ToolCallTrace(
            call_id=cid,
            tool_name=tool,
            round_index=round_index,
            status=status,
            reason_code=reason,
            duration_ms=duration,
            arguments_summary={k: v for k, v in (summary or {}).items() if v is not None},
            rejected_argument_names=rejected or [],
            clamped=clamped,
            result_count=payload.count if payload else None,
            evidence_ids=(payload.evidence_ids[:12] if payload else []),
            execution_mode=mode,
        )
        return ToolOutcome(
            trace=trace, model_content=self._content(status, reason, payload), payload=payload
        )

    def _content(self, status: ToolStatus, reason: str | None, payload: ToolPayload | None) -> str:
        if status is ToolStatus.SUCCEEDED and payload is not None:
            data = payload.result.model_dump(mode="json", exclude_none=True)
            data = _escape(get_redactor().redact(data))
            text_out, _ = fit_to_limit(data, self._limits.max_result_chars)
            return text_out
        message = {
            "UNKNOWN_TOOL": "No such tool. Use only the provided tools.",
            "INVALID_ARGUMENTS_JSON": "Arguments must be a small JSON object.",
            "FORBIDDEN_ARGUMENT": "Identity and scope are fixed by the system; do not pass them.",
            "UNKNOWN_ARGUMENT": "Unknown argument. Use only the arguments in the tool schema.",
            "INVALID_ARGUMENT": "An argument has an invalid type or value.",
            "DUPLICATE_CALL": "You already made this exact call; its result is above.",
            "NO_INTEGRATION_SCOPE": "No integration is in scope for this ticket; do not retry.",
            "CALL_CAP": "The call limit was reached; no further calls will run.",
            "TOOL_TIMEOUT": "The lookup timed out.",
            "TOOL_ERROR": "The lookup failed.",
        }.get(reason or "", "Not executed.")
        body = {"status": status.value.lower(), "reason_code": reason, "message": message}
        return json.dumps(body, separators=(",", ":"))
