"""``python -m app.agents.smoke_tools`` - LIVE Groq native tool-calling smoke test (opt-in).

Purpose (docs/09_AGENTIC_UPGRADE_IMPLEMENTATION_PLAN.md section 5): find out, with the smallest
possible spend, whether the configured Groq model supports *local function calling* through the Groq
SDK before any Evidence Agent is built. It is deliberately isolated: it builds its own ``groq.Groq``
client, imports nothing from the analysis workflow, the adapters or the database, and uses a
**synthetic** one-tool schema with no customer data.

Requests (hard cap 3):

* **S1** - tools + ``tool_choice="auto"``: expect ``finish_reason == "tool_calls"`` and a call to
  ``get_integration_status`` with JSON-object arguments. ``parallel_tool_calls=False`` is sent
  unless ``--no-parallel-flag`` is given.
* **S2** - follow-up carrying the assistant tool-call message and a synthetic tool result: expect
  a normal final message (``finish_reason == "stop"``, no further tool call).
* **S3** (optional) - the same tools *plus* a strict ``response_format`` JSON schema, to document
  whether the two can be combined. The application never combines them; this only records the
  provider's behaviour.

Exit codes: ``0`` verified; ``2`` completed but failed (the model/API does not behave as
required); ``3`` stopped on a stop condition (HTTP 401/403/404/429, connection failure or timeout,
unexpected response shape, the time budget, or a missing key/model) - no retry is ever attempted.

What is printed and saved: model id, HTTP status codes, finish reasons, tool names, token counts,
latencies, and the names of the request parameters that were sent. **Never** the API key, the
prompts, or the model's text. Everything it reports is a **live-provider** result; nothing here is
mocked (the unit tests inject a mock transport instead).

Reads ``GROQ_API_KEY`` and ``LLM_MODEL`` from the process environment (process env wins) and, only
if ``--env-file`` is given, from that file. No other setting is read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import groq
import httpx

EXIT_VERIFIED = 0
EXIT_FAILED = 2
EXIT_STOPPED = 3

MAX_REQUESTS_HARD_CAP = 3
DEFAULT_MAX_SECONDS = 90.0
PER_REQUEST_TIMEOUT = 40.0
MAX_COMPLETION_TOKENS = 400
TOOL_NAME = "get_integration_status"

_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")

SYSTEM = "You are a test assistant. When asked about connector status, call the provided tool."
USER = "Please check the status of the demo integration by calling the tool."
TOOL_RESULT = json.dumps({"status": "connected", "last_success_at": "2026-11-17T09:00:00Z"})

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Return the status of the demo integration connector.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }
]

S3_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "smoke_output",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}


class _Stop(Exception):
    """A stop condition: report it and end the run. Never retried."""

    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail or {}


def _safe_token(value: object) -> str | None:
    return value if isinstance(value, str) and _SAFE_TOKEN.match(value) else None


def _error_facts(exc: groq.APIStatusError) -> dict[str, Any]:
    """Status plus the provider's short, allowlisted ``code``/``type``; never the message text."""
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else {}
    message = str(getattr(exc, "message", "") or "").lower()
    return {
        "http": getattr(exc, "status_code", None),
        "error_code": _safe_token(err.get("code")) if isinstance(err, dict) else None,
        "error_type": _safe_token(err.get("type")) if isinstance(err, dict) else None,
        "mentions_parallel_tool_calls": "parallel" in message,
    }


# --------------------------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------------------------
def read_env_file(path: Path, wanted: tuple[str, ...]) -> dict[str, str]:
    """Only the ``wanted`` keys of a ``KEY=VALUE`` file (comments, blanks and quotes handled).

    Names match case-insensitively, exactly like the application's settings loader, so a file that
    spells the key ``Groq_API_KEY`` works here too. Results are keyed by the canonical ``wanted``
    name.
    """
    canonical = {name.upper(): name for name in wanted}
    found: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if key.upper() in canonical:
            found[canonical[key.upper()]] = value.strip().strip("'\"")
    return found


def _env_get(env: Mapping[str, str], name: str) -> str:
    """``env[name]`` with a case-insensitive fallback (POSIX environments are case-sensitive)."""
    if env.get(name):
        return env[name]
    for key, value in env.items():
        if key.upper() == name and value:
            return value
    return ""


def resolve_credentials(
    env: Mapping[str, str], env_file: Path | None, model_override: str | None
) -> tuple[str | None, str | None]:
    """(api_key, model); process env wins over the optional file; ``--model`` wins over both."""
    from_file = read_env_file(env_file, ("GROQ_API_KEY", "LLM_MODEL")) if env_file else {}
    key = (_env_get(env, "GROQ_API_KEY") or from_file.get("GROQ_API_KEY") or "").strip() or None
    model = (
        model_override or _env_get(env, "LLM_MODEL") or from_file.get("LLM_MODEL") or ""
    ).strip() or None
    return key, model


# --------------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------------
class _Smoke:
    def __init__(
        self,
        client: Any,
        model: str,
        *,
        max_requests: int,
        max_seconds: float,
        clock: Callable[[], float],
        send_parallel_flag: bool,
    ) -> None:
        self.client = client
        self.model = model
        self.max_requests = min(max_requests, MAX_REQUESTS_HARD_CAP)
        self.max_seconds = max_seconds
        self.clock = clock
        self.send_parallel_flag = send_parallel_flag
        self.started = clock()
        self.requests = 0
        self.steps: list[dict[str, Any]] = []
        self.reasoning_field_seen = False
        self.usage_seen: list[bool] = []

    # -- one provider request --------------------------------------------------------------
    def _request(self, step: str, kwargs: dict[str, Any]) -> tuple[Any | None, dict[str, Any]]:
        """(response or None, step record). Raises :class:`_Stop` for stop conditions."""
        record: dict[str, Any] = {"step": step, "sent_params": sorted(kwargs)}
        if self.requests >= self.max_requests:
            raise _Stop("MAX_REQUESTS", record)
        elapsed = self.clock() - self.started
        if elapsed >= self.max_seconds:
            raise _Stop("TIME_BUDGET", record)
        kwargs["timeout"] = max(1.0, min(PER_REQUEST_TIMEOUT, self.max_seconds - elapsed))
        record["sent_params"] = sorted(kwargs)
        self.requests += 1
        started = self.clock()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            retry_after = (
                exc.response.headers.get("retry-after") if exc.response is not None else None
            )
            record.update(_error_facts(exc))
            record["retry_after_seconds"] = retry_after if (retry_after or "").isdigit() else None
            self.steps.append(record)
            raise _Stop("HTTP_429", record) from None
        except (groq.AuthenticationError, groq.PermissionDeniedError, groq.NotFoundError) as exc:
            record.update(_error_facts(exc))
            self.steps.append(record)
            raise _Stop(f"HTTP_{record['http']}", record) from None
        except (
            groq.APIStatusError
        ) as exc:  # 400, 5xx, ...: a failure of the step, not a stop condition
            record.update(_error_facts(exc))
            record["latency_ms"] = round((self.clock() - started) * 1000, 1)
            self.steps.append(record)
            return None, record
        except groq.APITimeoutError:
            self.steps.append(record)
            raise _Stop("TIMEOUT", record) from None
        except groq.APIConnectionError:
            self.steps.append(record)
            raise _Stop("CONNECTION_ERROR", record) from None

        record["latency_ms"] = round((self.clock() - started) * 1000, 1)
        record["http"] = 200
        choices = getattr(response, "choices", None)
        if not choices:
            self.steps.append(record)
            raise _Stop("UNEXPECTED_SHAPE", record)
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        has_usage = prompt_tokens is not None
        self.usage_seen.append(has_usage)
        record["usage"] = (
            {
                "prompt_tokens": int(prompt_tokens or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
            if has_usage
            else None
        )
        message = choices[0].message
        record["finish_reason"] = choices[0].finish_reason
        if getattr(message, "reasoning", None):
            self.reasoning_field_seen = True  # only the fact is kept, never the text
        calls = list(getattr(message, "tool_calls", None) or [])
        record["tool_calls"] = [self._summarise_call(c) for c in calls]
        record["content_chars"] = len(message.content or "")
        self.steps.append(record)
        return response, record

    @staticmethod
    def _summarise_call(call: Any) -> dict[str, Any]:
        function = getattr(call, "function", None)
        arguments = getattr(function, "arguments", None)
        is_object = False
        if isinstance(arguments, str):
            try:
                is_object = isinstance(json.loads(arguments), dict)
            except ValueError:
                is_object = False
        return {
            "id": _SAFE_ID.sub("", str(getattr(call, "id", "")))[:64],
            "type": getattr(call, "type", None),
            "name": _safe_token(getattr(function, "name", None)) or "invalid_name",
            "arguments_is_json_object": is_object,
        }

    # -- the steps ----------------------------------------------------------------------------
    def _base(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER},
            ],
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "temperature": 0,
            "reasoning_effort": "low",
        }
        if self.send_parallel_flag:
            kwargs["parallel_tool_calls"] = False
        return kwargs

    def step_s1(self) -> tuple[Any | None, str | None]:
        response, record = self._request("S1", self._base())
        if response is None:
            hint = (
                "rerun with --no-parallel-flag"
                if record.get("mentions_parallel_tool_calls")
                else None
            )
            record["hint"] = hint
            return None, f"HTTP_{record['http']}"
        if record["finish_reason"] != "tool_calls":
            return None, "WRONG_FINISH_REASON"
        calls = record["tool_calls"]
        if not calls:
            return None, "NO_TOOL_CALL"
        if calls[0]["name"] != TOOL_NAME:
            return None, "WRONG_TOOL_NAME"
        if not calls[0]["arguments_is_json_object"]:
            return None, "ARGUMENTS_NOT_JSON_OBJECT"
        if len(calls) > 1:
            record["note"] = "more_than_one_tool_call_in_one_message"
        return response, None

    def step_s2(self, s1_response: Any) -> str | None:
        message = s1_response.choices[0].message
        raw_calls = list(message.tool_calls)
        kwargs = self._base()
        kwargs["messages"] = [
            *kwargs["messages"],
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in raw_calls
                ],
            },
            *[{"role": "tool", "tool_call_id": c.id, "content": TOOL_RESULT} for c in raw_calls],
        ]
        response, record = self._request("S2", kwargs)
        if response is None:
            return f"HTTP_{record['http']}"
        if record["tool_calls"] or record["finish_reason"] == "tool_calls":
            return "MODEL_CALLED_TOOL_AGAIN"
        if record["finish_reason"] != "stop":
            return "WRONG_FINISH_REASON"
        if record["content_chars"] == 0:
            return "EMPTY_FINAL_MESSAGE"
        return None

    def step_s3(self) -> dict[str, Any]:
        kwargs = self._base()
        kwargs["response_format"] = S3_RESPONSE_FORMAT
        response, record = self._request("S3", kwargs)
        if response is None:
            record["outcome"] = "rejected"
        else:
            record["outcome"] = "accepted"
        return record


def run_tool_smoke(
    *,
    api_key: str | None,
    model: str | None,
    http_client: httpx.Client | None = None,
    max_requests: int = MAX_REQUESTS_HARD_CAP,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    send_parallel_flag: bool = True,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run the smoke test and return the report (never raises for provider problems)."""
    report: dict[str, Any] = {
        "kind": "LIVE Groq native tool-calling smoke test (synthetic prompt; no customer data)",
        "model": model,
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sdk_version": getattr(groq, "__version__", None),
        "parallel_tool_calls_sent": bool(send_parallel_flag),
        "max_requests": min(max_requests, MAX_REQUESTS_HARD_CAP),
        "steps": [],
        "verdict": None,
        "exit_code": EXIT_STOPPED,
    }
    if not api_key:
        report.update(verdict="STOPPED:NO_API_KEY", requests_made=0)
        return report
    if not model:
        report.update(verdict="STOPPED:NO_MODEL", requests_made=0)
        return report

    client = groq.Groq(api_key=api_key, max_retries=0, http_client=http_client)
    smoke = _Smoke(
        client,
        model,
        max_requests=max_requests,
        max_seconds=max_seconds,
        clock=clock,
        send_parallel_flag=send_parallel_flag,
    )
    verdict = "NATIVE_TOOL_CALLING_OK"
    exit_code = EXIT_VERIFIED
    s1_ok = s2_ok = False
    try:
        s1_response, s1_problem = smoke.step_s1()
        if s1_problem is not None or s1_response is None:
            verdict, exit_code = f"NATIVE_TOOL_CALLING_FAILED:S1:{s1_problem}", EXIT_FAILED
        else:
            s1_ok = True
            s2_problem = smoke.step_s2(s1_response)
            if s2_problem is not None:
                verdict, exit_code = f"NATIVE_TOOL_CALLING_FAILED:S2:{s2_problem}", EXIT_FAILED
            else:
                s2_ok = True
        if s1_ok:
            try:
                smoke.step_s3()
            except _Stop as stop:
                # S3 is informational: a stop here is reported but does not undo S1/S2.
                report["s3_stopped"] = stop.reason
    except _Stop as stop:
        verdict, exit_code = f"STOPPED:{stop.reason}", EXIT_STOPPED
        report["stop_detail"] = {k: v for k, v in stop.detail.items() if k != "step"}

    steps = {s["step"]: s for s in smoke.steps}
    s1, s3 = steps.get("S1"), steps.get("S3")
    report["steps"] = smoke.steps
    report["requests_made"] = smoke.requests
    report["verdict"] = verdict
    report["exit_code"] = exit_code
    report["assumptions"] = {
        "A1_tools_accepted_and_tool_call_returned": s1_ok,
        "A2_tool_call_shape_id_type_name_arguments": s1_ok,
        "A3_follow_up_with_tool_result_gives_final_message": s2_ok,
        "A4_tools_with_strict_json_schema": (s3 or {}).get("outcome", "not_run"),
        "A5_parallel_tool_calls_false": (
            "not_sent"
            if not send_parallel_flag
            else (
                "rejected"
                if s1 and s1.get("http") == 400 and s1.get("mentions_parallel_tool_calls")
                else ("accepted" if s1 and s1.get("http") == 200 else "undetermined")
            )
        ),
        "A6_usage_returned": bool(smoke.usage_seen) and all(smoke.usage_seen),
        "A7_reasoning_field_present": smoke.reasoning_field_seen,
    }
    return report


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"model={report['model']} sdk={report['sdk_version']} "
        f"requests={report.get('requests_made')}"
    )
    for s in report["steps"]:
        tools = ",".join(c["name"] for c in s.get("tool_calls", [])) or "-"
        usage = s.get("usage") or {}
        print(
            f"  {s['step']}: http={s.get('http')} finish={s.get('finish_reason', '-')} "
            f"tools={tools} "
            f"tokens={usage.get('prompt_tokens', '-')}/{usage.get('completion_tokens', '-')} "
            f"latency_ms={s.get('latency_ms', '-')} error={s.get('error_code') or '-'}"
            + (f" hint={s['hint']}" if s.get("hint") else "")
            + (f" S3={s['outcome']}" if s.get("outcome") else "")
        )
    print(f"verdict: {report['verdict']}")


def main(argv: list[str] | None = None, *, env: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.agents.smoke_tools",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", help="Groq model id (default: LLM_MODEL from the environment/file)"
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        choices=(2, 3),
        default=3,
        help="3 includes the optional S3 request",
    )
    parser.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    parser.add_argument(
        "--no-parallel-flag", action="store_true", help="do not send parallel_tool_calls=false"
    )
    parser.add_argument(
        "--env-file", type=Path, help="optional KEY=VALUE file (only two keys are read)"
    )
    parser.add_argument("--output", type=Path, help="write the JSON report here (never overwrites)")
    parser.add_argument("--force", action="store_true", help="allow --output to replace a file")
    args = parser.parse_args(argv)

    if not 1.0 <= args.max_seconds <= DEFAULT_MAX_SECONDS:
        parser.error(f"--max-seconds must be between 1 and {DEFAULT_MAX_SECONDS:g}")
    if args.output is not None and args.output.exists() and not args.force:
        # Checked before any request is made: never spend quota and then refuse to save the result.
        print(f"refusing to overwrite {args.output} (pass --force to replace it)", file=sys.stderr)
        return EXIT_STOPPED
    if args.env_file is not None and not args.env_file.is_file():
        print(f"env file not found: {args.env_file}", file=sys.stderr)
        return EXIT_STOPPED

    key, model = resolve_credentials(
        env if env is not None else os.environ, args.env_file, args.model
    )
    report = run_tool_smoke(
        api_key=key,
        model=model,
        max_requests=args.max_requests,
        max_seconds=args.max_seconds,
        send_parallel_flag=not args.no_parallel_flag,
    )
    _print_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"saved {args.output}")
    return int(report["exit_code"])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
