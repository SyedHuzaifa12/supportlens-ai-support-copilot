"""``python -m app.agents.smoke`` - LIVE Groq check (opt-in; spends a few hundred tokens).

Uses the real ``GROQ_API_KEY`` and ``LLM_MODEL`` from the environment to:

1. list the models the key can use and confirm ``LLM_MODEL`` is one of them;
2. make one real structured-output call (a ticket classification) and validate it with Pydantic.

Everything it prints is a **live-provider** result; nothing here is mocked. The key is never
printed. Exit code 0 = the configured model works for structured output.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from app.agents.llm import LLMError, build_llm_service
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


def run_smoke(settings: Settings) -> dict[str, Any]:
    llm = build_llm_service(settings)
    models = llm.list_models()
    ids = [m["id"] for m in models]
    report: dict[str, Any] = {
        "kind": "LIVE Groq smoke test (real API, not mocked)",
        "model": llm.model,
        "model_available_to_this_key": llm.model in ids,
        "models_available": ids,
    }
    if llm.model not in ids:
        report["status"] = "failed"
        report["error"] = "LLM_MODEL is not in the list of models this key can use"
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


def main() -> int:
    try:
        report = run_smoke(get_settings())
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
