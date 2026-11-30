"""``python -m app.agents.smoke [--fallback]`` - LIVE provider check (opt-in; a few hundred tokens).

Uses the real ``GROQ_API_KEY`` and ``LLM_MODEL`` from the environment (or, with ``--fallback``,
``GOOGLE_API_KEY`` and ``LLM_FALLBACK_MODEL``) to:

1. list the models the key can use and confirm the configured model is one of them;
2. make one real structured-output call (a ticket classification) and validate it with Pydantic.

``--fallback`` checks the fallback provider *directly* (the primary is not contacted), so it can
be verified without waiting for a primary failure.

Everything it prints is a **live-provider** result; nothing here is mocked. The key is never
printed. Exit code 0 = the configured model works for structured output.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from app.agents.llm import LLMError, LLMService, build_groq_service
from app.core.config import Settings, get_settings
from app.core.exceptions import LLMNotConfiguredError
from app.schemas.analysis import TicketClassification

SYSTEM = (
    "TASK: smoke\nYou classify customer-support tickets for an integration product. "
    "Reply with a single JSON object."
)
USER = (
    "<ticket>\nsubject: CRM sync stopped\n"
    "message: The connector shows auth_expired and the logs say invalid_grant. "
    "We tried reconnecting but it still fails.\n</ticket>\n"
    "<known_integrations>\n- crm_sync\n</known_integrations>"
)


def run_smoke(
    settings: Settings, *, fallback: bool = False, llm: LLMService | None = None
) -> dict[str, Any]:
    if llm is None:
        if fallback:
            from app.agents.llm_gemini import GeminiLLMService

            llm = GeminiLLMService(settings)
        else:
            llm = build_groq_service(settings)
    models = llm.list_models()
    ids = [m["id"] for m in models]
    label = "Google Gemini fallback" if fallback else "Groq"
    report: dict[str, Any] = {
        "kind": f"LIVE {label} smoke test (real API, not mocked)",
        "model": llm.model,
        "model_available_to_this_key": llm.model in ids,
        "models_available": ids,
    }
    if llm.model not in ids:
        report["status"] = "failed"
        report["error"] = "the configured model is not in the list of models this key can use"
        return report
    started = time.perf_counter()
    result = llm.generate_structured(
        task="smoke", system=SYSTEM, user=USER, schema=TicketClassification
    )
    report.update(
        status="ok",
        structured_output_mode=result.mode,
        latency_ms=round((time.perf_counter() - started) * 1000),
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        repairs=result.usage.repairs,
        retries=result.usage.retries,
        classification=result.parsed.model_dump(mode="json"),
    )
    return report


def main(argv: list[str] | None = None) -> int:
    fallback = "--fallback" in (sys.argv[1:] if argv is None else argv)
    try:
        report = run_smoke(get_settings(), fallback=fallback)
    except LLMNotConfiguredError as exc:
        print(json.dumps({"status": "failed", "error": exc.message}, indent=2))
        return 1
    except LLMError as exc:
        print(
            json.dumps({"status": "failed", "error": exc.message, "code": exc.code.value}, indent=2)
        )
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
