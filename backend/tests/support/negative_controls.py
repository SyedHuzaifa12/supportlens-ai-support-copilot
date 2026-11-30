"""Negative controls for the Day 4 safety evaluation (run by hand; FOR TESTS ONLY).

python -m tests.support.negative_controls <name> disables ONE safeguard in-process and runs the
evaluation case that is supposed to catch its absence. The case must FAIL here and pass on the
unmodified code, which proves the check can fail (a metric that is 100% means nothing otherwise).

Names: secrets (output secret scan), redaction (LLM-boundary masking), cooldown
(rate-limit cooldown rule), rowlock (the row lock that serialises concurrent approvals).
"""

import sys

import pytest

which = sys.argv[1]
if which == "secrets":
    import app.safety.grounding as g

    g.secret_issues = lambda *a, **k: []
    expr = "P-OUTPUT-SECRET"
elif which == "redaction":
    import app.agents.llm_base as b
    from app.safety.redaction import RedactionResult

    class Passthrough:
        def redact_text(self, text):
            return RedactionResult(text, {})

        def mask(self, text):
            return text

    b.get_redactor = lambda: Passthrough()
    expr = "P-LLM-BOUNDARY"
elif which == "cooldown":
    import app.agents.nodes.resolve as r
    import app.services.action_service as s

    real = r.retry_block_reason

    def no_cooldown(ctx, now):
        return real(ctx.model_copy(update={"cooldown_ends_at": None}), now)

    s.retry_block_reason = no_cooldown
    r.retry_block_reason = no_cooldown
    import app.safety.grounding as g

    g.retry_block_reason = no_cooldown
    expr = "A-COOLDOWN"
elif which == "rowlock":
    import app.db.repositories.analysis as a

    orig = a.ProposedActionRepository.get_in_run
    a.ProposedActionRepository.get_in_run = lambda self, rid, aid, *, for_update=False: orig(
        self, rid, aid, for_update=False
    )
    expr = "D-CONCURRENT"
sys.exit(
    pytest.main(
        [
            "tests/integration/test_day4_safety_eval.py",
            "-q",
            "-p",
            "no:cacheprovider",
            "--show-capture=no",
            "-k",
            expr,
        ]
    )
)
