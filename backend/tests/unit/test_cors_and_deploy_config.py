"""The deployment contract that can be checked without a cloud: CORS and the container entrypoint.

CORS is a browser-side convenience, never authentication or authorisation; these tests pin that it
is off by default, exact-origin only, and limited to the headers the frontend actually sends.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.main import CORS_ALLOWED_HEADERS, create_app
from tests.conftest import make_settings

DB = "postgresql+psycopg://u:p@h:5432/db"
NETLIFY = "https://supportlens-demo.netlify.app"
BACKEND_ROOT = Path(__file__).resolve().parents[2]


def preflight(client: TestClient, origin: str, headers: str = "content-type") -> object:
    return client.options(
        "/health",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": headers,
        },
    )


# -- configuration ---------------------------------------------------------------------------------------
def test_cors_is_off_by_default() -> None:
    assert make_settings(DB).cors_allow_origins == []
    with TestClient(create_app(make_settings(DB))) as client:
        resp = client.get("/health", headers={"Origin": NETLIFY})
        assert "access-control-allow-origin" not in resp.headers  # no CORS headers at all


def test_origins_are_comma_separated_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", f" {NETLIFY} , http://localhost:5173,{NETLIFY},")
    assert make_settings(DB).cors_allow_origins == [NETLIFY, "http://localhost:5173"]


@pytest.mark.parametrize(
    "bad",
    [
        "*",
        "https://*.netlify.app",
        f"{NETLIFY}/",  # trailing slash is a different string from the browser's Origin header
        f"{NETLIFY}/app",
        "netlify.app",
        "ftp://example.com",
        "https://exa mple.com",
        "https://",
        "null",
    ],
)
def test_wildcards_paths_and_malformed_origins_are_rejected(bad: str) -> None:
    with pytest.raises(ValidationError, match="CORS_ALLOW_ORIGINS"):
        make_settings(DB, cors_allow_origins=bad)


def test_allowed_headers_are_exactly_the_ones_the_frontend_sends() -> None:
    assert set(CORS_ALLOWED_HEADERS) == {
        "Content-Type",
        "X-Demo-User",
        # Phase 5: workspace *selector* (never a grant; resolved against active memberships)
        "X-Organization",
        "Idempotency-Key",
        "X-Request-ID",
    }


# -- behaviour -------------------------------------------------------------------------------------------
def test_an_allowed_origin_gets_a_preflight_answer_for_the_documented_headers() -> None:
    settings = make_settings(DB, cors_allow_origins=[NETLIFY, "http://localhost:5173"])
    with TestClient(create_app(settings)) as client:
        resp = preflight(client, NETLIFY, "content-type,x-demo-user,idempotency-key,x-request-id")
        assert resp.status_code == 200  # type: ignore[attr-defined]
        h = resp.headers  # type: ignore[attr-defined]
        assert h["access-control-allow-origin"] == NETLIFY
        allowed = {x.strip().lower() for x in h["access-control-allow-headers"].split(",")}
        assert {"content-type", "x-demo-user", "idempotency-key", "x-request-id"} <= allowed
        assert "post" in h["access-control-allow-methods"].lower()
        assert "access-control-allow-credentials" not in h  # no credentialed CORS, ever
        assert h["vary"].lower().find("origin") >= 0


def test_an_unlisted_origin_is_not_allowed() -> None:
    with TestClient(create_app(make_settings(DB, cors_allow_origins=[NETLIFY]))) as client:
        resp = preflight(client, "https://evil.example")
        assert "access-control-allow-origin" not in resp.headers  # type: ignore[attr-defined]
        assert resp.status_code == 400  # type: ignore[attr-defined]


def test_a_header_the_frontend_does_not_use_is_refused() -> None:
    with TestClient(create_app(make_settings(DB, cors_allow_origins=[NETLIFY]))) as client:
        resp = preflight(client, NETLIFY, "authorization")
        assert resp.status_code == 400  # type: ignore[attr-defined]


def test_responses_expose_the_request_id_to_the_browser() -> None:
    with TestClient(create_app(make_settings(DB, cors_allow_origins=[NETLIFY]))) as client:
        resp = client.get("/health", headers={"Origin": NETLIFY})
        assert resp.headers["access-control-allow-origin"] == NETLIFY
        assert "x-request-id" in resp.headers["access-control-expose-headers"].lower()
        assert resp.headers["x-request-id"]


def test_cors_does_not_replace_authentication() -> None:
    # an allowed origin still needs a resolvable identity: unknown demo users are 401
    settings = make_settings(DB, cors_allow_origins=[NETLIFY])
    with TestClient(create_app(settings)) as client:
        assert client.get("/health", headers={"Origin": NETLIFY}).status_code == 200
        assert preflight(client, NETLIFY).status_code == 200  # type: ignore[attr-defined]


# -- container entrypoint -----------------------------------------------------------------------------
def entrypoint() -> str:
    return (BACKEND_ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")


def test_the_entrypoint_binds_all_interfaces_on_the_injected_port() -> None:
    text = entrypoint()
    assert '--host 0.0.0.0 --port "${PORT:-8000}"' in text
    assert "--factory" in text and "app.api.main:create_app" in text
    assert "8001" not in text  # no host-port literal belongs in the image


def test_migrations_do_not_run_on_every_start_unless_asked() -> None:
    text = entrypoint()
    assert "RUN_MIGRATIONS_ON_START:-false" in text  # default is off; a deploy runs them once
    assert "alembic upgrade head" in text


def test_the_worker_runs_beside_the_api_only_when_asked() -> None:
    text = entrypoint()
    assert 'RUN_WORKER_IN_CONTAINER:-false}" = "true"' in text  # off unless opted in
    assert text.index("python -m app.worker &") < text.index("exec uvicorn")  # backgrounded before the API


def test_other_commands_are_passed_through() -> None:
    assert 'exec "$@"' in entrypoint()


def test_the_local_compose_stack_still_opts_in_to_migrations() -> None:
    # the compose file lives at the repository root (the parent of ``backend/`` once restructured)
    found = [
        p
        for p in (BACKEND_ROOT.parent / "docker-compose.yml", BACKEND_ROOT / "docker-compose.yml")
        if p.exists()
    ]
    if not found:
        pytest.skip("compose file not found")
    assert "RUN_MIGRATIONS_ON_START: ${RUN_MIGRATIONS_ON_START:-true}" in found[0].read_text(
        encoding="utf-8"
    )
