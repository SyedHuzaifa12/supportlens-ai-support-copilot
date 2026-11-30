"""P0.2 - the opt-in native tool-calling smoke script, tested WITHOUT any live call.

The real Groq SDK runs against ``httpx`` mock transports (the same boundary as the other adapter tests), so
request building and response parsing are exercised while no network call is made and no quota is spent.
Everything here is a *mocked-provider* result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.agents import smoke_tools
from app.agents.smoke_tools import (
    EXIT_FAILED,
    EXIT_STOPPED,
    EXIT_VERIFIED,
    SYSTEM,
    TOOL_NAME,
    USER,
    read_env_file,
    resolve_credentials,
    run_tool_smoke,
)
from tests.support.groq_mock import ScriptedTransport, Step, chat_completion, error_response

KEY = "gsk_TEST_ONLY_smoke_key_0000000000000000000000"
MODEL = "openai/gpt-oss-20b"
FINAL_TEXT = "The demo integration is connected."
REASONING_TEXT = "private chain of thought that must never be saved"


def tool_call_completion(
    *,
    name: str = TOOL_NAME,
    arguments: str = "{}",
    call_id: str = "call_abc123",
    finish_reason: str = "tool_calls",
    extra_calls: int = 0,
    reasoning: str | None = None,
    usage: bool = True,
) -> httpx.Response:
    calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    ]
    calls += [
        {"id": f"{call_id}_{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}
        for i in range(extra_calls)
    ]
    message: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": calls}
    if reasoning:
        message["reasoning"] = reasoning
    body: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 310, "completion_tokens": 42, "total_tokens": 352}
    return httpx.Response(200, json=body)


def final_message(text: str = FINAL_TEXT) -> httpx.Response:
    return chat_completion(text, finish_reason="stop", prompt_tokens=360, completion_tokens=18)


def bad_request(message: str = "tools are not supported for this model") -> httpx.Response:
    return error_response(400, message)


def run(*steps: Step, **kwargs: Any) -> tuple[dict[str, Any], ScriptedTransport]:
    transport = ScriptedTransport(*steps)
    report = run_tool_smoke(
        api_key=kwargs.pop("api_key", KEY),
        model=kwargs.pop("model", MODEL),
        http_client=httpx.Client(transport=transport),
        **kwargs,
    )
    assert len(transport.requests) <= 3, "the hard cap of three requests was exceeded"
    return report, transport


# -- the happy path -----------------------------------------------------------------------------------------------------
def test_full_run_verifies_native_tool_calling_and_documents_the_s3_incompatibility() -> None:
    report, transport = run(
        tool_call_completion(reasoning=REASONING_TEXT),
        final_message(),
        bad_request("cannot combine"),
    )
    assert report["verdict"] == "NATIVE_TOOL_CALLING_OK"
    assert report["exit_code"] == EXIT_VERIFIED and report["requests_made"] == 3
    assert [s["step"] for s in report["steps"]] == ["S1", "S2", "S3"]

    s1, s2, s3 = transport.requests
    # S1: a tools request, no response_format, one synthetic tool, sequential calls requested, small cap
    assert s1["model"] == MODEL and s1["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in s1["tools"]] == [TOOL_NAME]
    assert "response_format" not in s1
    assert s1["parallel_tool_calls"] is False
    assert s1["max_completion_tokens"] == 400 and s1["reasoning_effort"] == "low"
    # S2: echoes the assistant tool call and answers it with a tool message carrying the same id
    roles = [m["role"] for m in s2["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assistant, tool = s2["messages"][2], s2["messages"][3]
    assert assistant["tool_calls"][0]["id"] == "call_abc123" == tool["tool_call_id"]
    assert assistant["tool_calls"][0]["function"]["name"] == TOOL_NAME
    assert "response_format" not in s2
    # S3: tools AND a strict response_format - recorded only, never used by the application
    assert s3["tools"] and s3["response_format"]["type"] == "json_schema"

    a = report["assumptions"]
    assert (
        a["A1_tools_accepted_and_tool_call_returned"]
        and a["A3_follow_up_with_tool_result_gives_final_message"]
    )
    assert a["A4_tools_with_strict_json_schema"] == "rejected"
    assert a["A5_parallel_tool_calls_false"] == "accepted"
    assert a["A6_usage_returned"] is True and a["A7_reasoning_field_present"] is True
    assert report["steps"][0]["usage"] == {"prompt_tokens": 310, "completion_tokens": 42}
    assert report["steps"][0]["tool_calls"] == [
        {
            "id": "call_abc123",
            "type": "function",
            "name": TOOL_NAME,
            "arguments_is_json_object": True,
        }
    ]


def test_nothing_sensitive_reaches_the_report() -> None:
    report, _ = run(
        tool_call_completion(reasoning=REASONING_TEXT),
        final_message(),
        bad_request("provider detail xyz"),
    )
    text = json.dumps(report)
    for forbidden in (KEY, SYSTEM, USER, FINAL_TEXT, REASONING_TEXT, "provider detail xyz"):
        assert forbidden not in text


def test_two_requests_skip_the_optional_s3() -> None:
    report, transport = run(tool_call_completion(), final_message(), max_requests=2)
    assert report["verdict"] == "NATIVE_TOOL_CALLING_OK" and len(transport.requests) == 2
    assert report["assumptions"]["A4_tools_with_strict_json_schema"] == "not_run"


def test_a_request_budget_above_three_is_clamped_to_three() -> None:
    report, transport = run(
        tool_call_completion(), final_message(), final_message(), max_requests=99
    )
    assert len(transport.requests) == 3 and report["max_requests"] == 3


def test_s3_accepted_by_the_provider_is_recorded_not_assumed() -> None:
    report, _ = run(tool_call_completion(), final_message(), final_message("{}"))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_OK"
    assert report["assumptions"]["A4_tools_with_strict_json_schema"] == "accepted"


def test_no_parallel_flag_is_not_sent_when_disabled() -> None:
    report, transport = run(
        tool_call_completion(), final_message(), final_message(), send_parallel_flag=False
    )
    assert all("parallel_tool_calls" not in r for r in transport.requests)
    assert report["assumptions"]["A5_parallel_tool_calls_false"] == "not_sent"


# -- failures (the run completes but the model/API does not behave as required): exit 2 ---------------------------------
def test_plain_text_instead_of_a_tool_call_fails_s1_and_stops_spending() -> None:
    report, transport = run(final_message())
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:WRONG_FINISH_REASON"
    assert report["exit_code"] == EXIT_FAILED and len(transport.requests) == 1


def test_tool_calls_finish_reason_without_a_call_fails() -> None:
    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    report, _ = run(httpx.Response(200, json=body))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:NO_TOOL_CALL"


def test_the_wrong_tool_name_fails() -> None:
    report, transport = run(tool_call_completion(name="drop_database"))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:WRONG_TOOL_NAME"
    assert len(transport.requests) == 1


@pytest.mark.parametrize("arguments", ["not json", "[1, 2]", '"text"'])
def test_arguments_that_are_not_a_json_object_fail(arguments: str) -> None:
    report, _ = run(tool_call_completion(arguments=arguments))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:ARGUMENTS_NOT_JSON_OBJECT"


def test_more_than_one_call_in_a_message_is_noted_but_still_verifies() -> None:
    report, _ = run(tool_call_completion(extra_calls=1), final_message(), bad_request())
    assert report["verdict"] == "NATIVE_TOOL_CALLING_OK"
    assert report["steps"][0]["note"] == "more_than_one_tool_call_in_one_message"


def test_http_400_on_s1_fails_without_leaking_the_provider_message() -> None:
    report, transport = run(bad_request("this model does not support tools org_SECRET123"))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:HTTP_400"
    assert report["exit_code"] == EXIT_FAILED and len(transport.requests) == 1
    assert "org_SECRET123" not in json.dumps(report)


def test_a_rejected_parallel_flag_is_reported_with_a_rerun_hint() -> None:
    report, _ = run(bad_request("parallel_tool_calls is not supported for this model"))
    assert report["steps"][0]["hint"] == "rerun with --no-parallel-flag"
    assert report["assumptions"]["A5_parallel_tool_calls_false"] == "rejected"


def test_a_5xx_is_a_failed_step_not_a_stop_condition() -> None:
    report, _ = run(error_response(503, "overloaded"))
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S1:HTTP_503"
    assert report["exit_code"] == EXIT_FAILED


def test_the_model_calling_the_tool_again_after_the_result_fails_s2() -> None:
    report, _ = run(tool_call_completion(), tool_call_completion(call_id="call_2"), bad_request())
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S2:MODEL_CALLED_TOOL_AGAIN"
    assert report["exit_code"] == EXIT_FAILED


def test_an_empty_final_message_fails_s2() -> None:
    report, _ = run(
        tool_call_completion(), chat_completion("", finish_reason="stop"), bad_request()
    )
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S2:EMPTY_FINAL_MESSAGE"


def test_http_400_on_s2_fails() -> None:
    report, _ = run(tool_call_completion(), bad_request("tool message rejected"), bad_request())
    assert report["verdict"] == "NATIVE_TOOL_CALLING_FAILED:S2:HTTP_400"


# -- stop conditions: exit 3, never retried -----------------------------------------------------------------------------
@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_and_not_found_errors_stop_immediately(status: int) -> None:
    report, transport = run(error_response(status, "nope"), final_message())
    assert report["verdict"] == f"STOPPED:HTTP_{status}"
    assert report["exit_code"] == EXIT_STOPPED and len(transport.requests) == 1


def test_a_429_stops_and_reports_retry_after_without_waiting() -> None:
    report, transport = run(
        error_response(429, "rate limited", {"retry-after": "17"}), final_message()
    )
    assert report["verdict"] == "STOPPED:HTTP_429" and report["exit_code"] == EXIT_STOPPED
    assert report["stop_detail"]["retry_after_seconds"] == "17"
    assert len(transport.requests) == 1  # no retry, even though the SDK could have retried


def test_a_429_on_the_second_request_stops_the_run() -> None:
    report, transport = run(
        tool_call_completion(), error_response(429, "rate limited"), final_message()
    )
    assert report["verdict"] == "STOPPED:HTTP_429" and len(transport.requests) == 2


def test_an_unexpected_response_shape_stops() -> None:
    body = {"id": "x", "object": "chat.completion", "created": 1, "model": MODEL, "choices": []}
    report, _ = run(httpx.Response(200, json=body))
    assert report["verdict"] == "STOPPED:UNEXPECTED_SHAPE" and report["exit_code"] == EXIT_STOPPED


def test_a_connection_failure_stops() -> None:
    report, transport = run(httpx.ConnectError("boom"))
    assert report["verdict"] == "STOPPED:CONNECTION_ERROR" and report["exit_code"] == EXIT_STOPPED
    assert len(transport.requests) == 1


def test_a_timeout_stops() -> None:
    report, _ = run(httpx.ReadTimeout("slow"))
    assert report["verdict"] == "STOPPED:TIMEOUT" and report["exit_code"] == EXIT_STOPPED


def test_the_time_budget_stops_before_the_next_request() -> None:
    ticks = iter([0.0, 0.0, 0.1, 0.2, 200.0, 200.0, 200.0, 200.0])
    report, transport = run(
        tool_call_completion(),
        final_message(),
        max_seconds=90.0,
        clock=lambda: next(ticks, 200.0),
    )
    assert report["verdict"] == "STOPPED:TIME_BUDGET" and report["exit_code"] == EXIT_STOPPED
    assert len(transport.requests) == 1


def test_a_missing_key_or_model_stops_with_zero_requests() -> None:
    for kwargs, reason in (({"api_key": None}, "NO_API_KEY"), ({"model": None}, "NO_MODEL")):
        transport = ScriptedTransport(final_message())
        report = run_tool_smoke(
            api_key=kwargs.get("api_key", KEY),
            model=kwargs.get("model", MODEL),
            http_client=httpx.Client(transport=transport),
        )
        assert report["verdict"] == f"STOPPED:{reason}" and report["exit_code"] == EXIT_STOPPED
        assert report["requests_made"] == 0 and transport.requests == []


# -- credentials and CLI wiring (the live run itself is never invoked here) -------------------------------------------
def test_env_file_reader_returns_only_the_two_wanted_keys(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text(
        "# comment\n\nGROQ_API_KEY='quoted-key'\nexport LLM_MODEL=\"m-1\"\nOTHER_SECRET=never-read\nBROKEN\n",
        encoding="utf-8",
    )
    assert read_env_file(f, ("GROQ_API_KEY", "LLM_MODEL")) == {
        "GROQ_API_KEY": "quoted-key",
        "LLM_MODEL": "m-1",
    }


def test_credential_precedence_is_cli_then_process_env_then_file(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("GROQ_API_KEY=file-key\nLLM_MODEL=file-model\n", encoding="utf-8")
    assert resolve_credentials({}, f, None) == ("file-key", "file-model")
    env = {"GROQ_API_KEY": "env-key", "LLM_MODEL": "env-model"}
    assert resolve_credentials(env, f, None) == ("env-key", "env-model")
    assert resolve_credentials(env, f, "cli-model") == ("env-key", "cli-model")
    assert resolve_credentials({}, None, None) == (None, None)
    assert resolve_credentials({"LLM_MODEL": "  "}, None, None) == (None, None)  # blank = unset


def test_env_names_match_case_insensitively_like_the_application_settings(tmp_path: Path) -> None:
    """A real .env spelled the key ``Groq_API_KEY``; the application accepts it, so must this script."""
    f = tmp_path / ".env"
    f.write_text("Groq_API_KEY=mixed-case-key\nllm_model=lower-model\n", encoding="utf-8")
    assert read_env_file(f, ("GROQ_API_KEY", "LLM_MODEL")) == {
        "GROQ_API_KEY": "mixed-case-key",
        "LLM_MODEL": "lower-model",
    }
    assert resolve_credentials({}, f, None) == ("mixed-case-key", "lower-model")
    assert resolve_credentials({"groq_api_key": "env-mixed"}, f, "m") == ("env-mixed", "m")
    assert (
        resolve_credentials({"GROQ_API_KEY": "exact", "groq_api_key": "other"}, None, None)[0]
        == "exact"
    )


class _Recorder:
    def __init__(self, report: dict[str, Any] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.report = report or {
            "model": MODEL,
            "sdk_version": "x",
            "steps": [],
            "verdict": "NATIVE_TOOL_CALLING_OK",
            "exit_code": 0,
            "requests_made": 0,
        }

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.report


def test_cli_passes_the_options_through_and_never_prints_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(smoke_tools, "run_tool_smoke", recorder)
    out = tmp_path / "reports" / "smoke.json"
    code = smoke_tools.main(
        ["--max-requests", "2", "--no-parallel-flag", "--output", str(out)],
        env={"GROQ_API_KEY": KEY, "LLM_MODEL": MODEL},
    )
    assert code == EXIT_VERIFIED
    call = recorder.calls[0]
    assert (call["api_key"], call["model"]) == (KEY, MODEL)
    assert call["max_requests"] == 2 and call["send_parallel_flag"] is False
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "NATIVE_TOOL_CALLING_OK"


def test_cli_refuses_to_overwrite_an_existing_report_before_spending_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(smoke_tools, "run_tool_smoke", recorder)
    out = tmp_path / "smoke.json"
    out.write_text("{}", encoding="utf-8")
    code = smoke_tools.main(["--output", str(out)], env={"GROQ_API_KEY": KEY, "LLM_MODEL": MODEL})
    assert code == EXIT_STOPPED and recorder.calls == [] and out.read_text(encoding="utf-8") == "{}"
    assert (
        smoke_tools.main(
            ["--output", str(out), "--force"], env={"GROQ_API_KEY": KEY, "LLM_MODEL": MODEL}
        )
        == 0
    )
    assert len(recorder.calls) == 1


def test_cli_rejects_a_missing_env_file_without_a_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(smoke_tools, "run_tool_smoke", recorder)
    assert smoke_tools.main(["--env-file", str(tmp_path / "missing.env")], env={}) == EXIT_STOPPED
    assert recorder.calls == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--max-requests", "4"],
        ["--max-requests", "1"],
        ["--max-seconds", "120"],
        ["--max-seconds", "0"],
    ],
)
def test_cli_enforces_the_hard_limits(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        smoke_tools.main(argv, env={})
    assert exc.value.code == 2


def test_the_script_is_isolated_from_the_analysis_workflow() -> None:
    source = Path(smoke_tools.__file__).read_text(encoding="utf-8")
    assert "from app." not in source and "import app." not in source
