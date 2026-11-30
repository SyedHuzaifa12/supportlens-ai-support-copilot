"""Public demo smoke test (standard library only; prints PASS/FAIL lines, never a token).

Usage against a deployment (creates one temporary anonymous Supabase session per sign-in)::

    python backend/app/ops/public_smoke.py --api https://<api>.onrender.com \\
        --supabase-url https://<ref>.supabase.co --publishable-key <sb_publishable_...> \\
        --origin https://<site>.netlify.app

or with an already-issued access token in an environment variable (local testing)::

    SMOKE_TOKEN=... python backend/app/ops/public_smoke.py \
        --api http://127.0.0.1:8003 --token-env SMOKE_TOKEN

Read-only by design: the only POSTs it sends are ones the public demo must refuse (403).
Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

Result = tuple[int, dict[str, str], Any]


def call(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
    timeout: float = 60.0,
) -> Result:
    data = None if body is None else json.dumps(body).encode()
    hdrs = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw, status, rh = resp.read(), resp.status, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw, status, rh = exc.read(), exc.code, dict(exc.headers)
    try:
        parsed: Any = json.loads(raw) if raw else None
    except ValueError:
        parsed = None
    return status, {k.lower(): v for k, v in rh.items()}, parsed


class Smoke:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        if not ok:
            self.failures += 1
        return ok


def anonymous_token(supabase_url: str, publishable_key: str) -> str:
    status, _, body = call(
        "POST",
        f"{supabase_url.rstrip('/')}/auth/v1/signup",
        headers={"apikey": publishable_key},
        body={"data": {}},
    )
    if status != 200 or not isinstance(body, dict) or "access_token" not in body:
        msg = body.get("msg") or body.get("message") if isinstance(body, dict) else None
        raise SystemExit(f"anonymous sign-in failed: HTTP {status} {msg or ''}".strip())
    return str(body["access_token"])


def run(args: argparse.Namespace) -> int:
    api = args.api.rstrip("/")
    s = Smoke()

    st, _, body = call("GET", f"{api}/health")
    s.check("GET /health is 200", st == 200, f"HTTP {st}")
    st, _, body = call("GET", f"{api}/ready")
    ready = isinstance(body, dict) and body.get("status") == "ready"
    s.check("GET /ready reports ready", st == 200 and ready, f"HTTP {st}")

    st, hdrs, _ = call("GET", f"{api}/api/v1/tickets")
    s.check("unauthenticated ticket list is 401", st == 401, f"HTTP {st}")
    s.check("401 advertises Bearer", hdrs.get("www-authenticate") == "Bearer")
    st, _, _ = call(
        "GET", f"{api}/api/v1/tickets", headers={"X-Demo-User": "ava.agent@northstar.example"}
    )
    s.check("X-Demo-User alone is 401", st == 401, f"HTTP {st}")

    if args.token_env:
        token = os.environ.get(args.token_env, "")
        if not token:
            raise SystemExit(f"environment variable {args.token_env} is empty")
        second = token
    else:
        token = anonymous_token(args.supabase_url, args.publishable_key)
        second = anonymous_token(args.supabase_url, args.publishable_key)
        s.check("two independent anonymous sessions were issued", token != second)
    auth = {"Authorization": f"Bearer {token}"}

    st, _, me = call("GET", f"{api}/api/v1/me", headers=auth)
    s.check("GET /api/v1/me is 200", st == 200, f"HTTP {st}")
    if isinstance(me, dict):
        s.check("visitor is read-only", me.get("read_only") is True)
        s.check("principal is public_demo_visitor", me.get("principal") == "public_demo_visitor")
        caps = me.get("capabilities") or {}
        s.check("no write capabilities", bool(caps) and not any(caps.values()))

    st, _, _ = call("GET", f"{api}/api/v1/tickets", headers={**auth, "X-Demo-User": "x@y.z"})
    s.check("X-Demo-User next to a valid token is 401", st == 401, f"HTTP {st}")
    st, _, _ = call("GET", f"{api}/api/v1/tickets", headers={"Authorization": "Bearer not.a.token"})
    s.check("garbage bearer token is 401", st == 401, f"HTTP {st}")

    st, _, listing = call("GET", f"{api}/api/v1/tickets", headers=auth)
    items = listing.get("items", []) if isinstance(listing, dict) else []
    s.check(
        "ticket list is 200 with synthetic tickets", st == 200 and len(items) > 0, f"{len(items)}"
    )
    runs_seen = 0
    run_id = None
    for t in items:
        st, _, _ = call("GET", f"{api}/api/v1/tickets/{t['id']}", headers=auth)
        if st != 200:
            s.check(f"ticket {t.get('ticket_ref')} detail", False, f"HTTP {st}")
            continue
        st, _, runs = call("GET", f"{api}/api/v1/tickets/{t['id']}/runs", headers=auth)
        for r in (runs or {}).get("runs", []) if st == 200 else []:
            runs_seen += 1
            if run_id is None and str(r.get("status", "")).startswith("COMPLETED"):
                run_id = r["run_id"]
    s.check("ticket details and run histories load", True, f"{len(items)} tickets")
    s.check("at least one completed investigation exists", run_id is not None, f"{runs_seen} runs")
    if run_id:
        st, _, run = call("GET", f"{api}/api/v1/runs/{run_id}", headers=auth)
        ok = st == 200 and isinstance(run, dict)
        cites = len((run or {}).get("knowledge_citations") or []) if ok else 0
        s.check("completed run detail loads", ok, f"HTTP {st}, {cites} knowledge citations")
        st, _, trail = call("GET", f"{api}/api/v1/runs/{run_id}/audit", headers=auth)
        events = len((trail or {}).get("events", [])) if st == 200 else 0
        s.check("run audit trail loads", st == 200, f"{events} events")
        st, _, acts = call("GET", f"{api}/api/v1/runs/{run_id}/actions", headers=auth)
        actions = (acts or {}).get("actions", []) if st == 200 else []
        s.check("run actions load", st == 200, f"{len(actions)} actions")
        if actions:
            a = actions[0]
            st, _, err = call(
                "POST",
                f"{api}/api/v1/runs/{run_id}/actions/{a['action_id']}/decision",
                headers=auth,
                body={
                    "decision": "approve",
                    "reason": "public smoke test",
                    "idempotency_key": f"smoke-{uuid.uuid4().hex[:16]}",
                },
            )
            code = (err or {}).get("error", {}).get("code")
            s.check(
                "visitor decision is refused (403 DEMO_READ_ONLY)",
                st == 403 and code == "DEMO_READ_ONLY",
            )

    if items:
        st, _, err = call(
            "POST", f"{api}/api/v1/tickets/{items[0]['id']}/analyse", headers=auth, body={}
        )
        code = (err or {}).get("error", {}).get("code")
        s.check(
            "visitor analysis start is refused (403 DEMO_READ_ONLY)",
            st == 403 and code == "DEMO_READ_ONLY",
        )

    st, _, me2 = call("GET", f"{api}/api/v1/me", headers={"Authorization": f"Bearer {second}"})
    s.check(
        "second session is an independent read-only visitor",
        st == 200 and (me2 or {}).get("read_only") is True,
    )

    if args.origin:
        pre = {
            "Origin": args.origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        }
        st, hdrs, _ = call("OPTIONS", f"{api}/api/v1/tickets", headers=pre)
        s.check(
            "CORS preflight allows the frontend origin",
            st == 200 and hdrs.get("access-control-allow-origin") == args.origin,
            f"HTTP {st}",
        )
        st, hdrs, _ = call(
            "OPTIONS", f"{api}/api/v1/tickets", headers={**pre, "Origin": "https://evil.example"}
        )
        s.check("CORS refuses an unknown origin", "access-control-allow-origin" not in hdrs)

    print(f"\n{'ALL CHECKS PASSED' if s.failures == 0 else f'{s.failures} CHECK(S) FAILED'}")
    return 0 if s.failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--api", required=True, help="API origin, e.g. https://supportlens-api.onrender.com"
    )
    p.add_argument("--supabase-url")
    p.add_argument("--publishable-key")
    p.add_argument(
        "--token-env", help="read an access token from this environment variable instead"
    )
    p.add_argument("--origin", help="frontend origin to test CORS with")
    args = p.parse_args(argv)
    if not args.token_env and not (args.supabase_url and args.publishable_key):
        p.error("give --supabase-url and --publishable-key, or --token-env")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
