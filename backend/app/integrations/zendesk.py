"""Zendesk REST/OAuth client (docs/18 D-1..D-3). Network boundary only - no persistence here.

* The host is always ``https://<subdomain>.zendesk.com`` with a validated subdomain, so a caller
  cannot point the server at an arbitrary URL (no SSRF).
* OAuth: authorization-code flow with PKCE (S256) and a single-use ``state``; least-privilege scopes
  (read-only unless the D-3 internal-note write is enabled).
* Errors are typed and sanitised: a provider response body, a token or a ticket's text never reaches
  an exception message or a log line.
* 429 carries ``Retry-After`` to the caller (the worker reschedules the job instead of sleeping).
"""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx

SUBDOMAIN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
READ_SCOPES = ("tickets:read", "users:read", "organizations:read")
WRITE_SCOPES = ("tickets:write",)


class ZendeskError(Exception):
    """Sanitised provider failure; ``code`` is what is stored and shown."""

    code = "ZENDESK_ERROR"
    retryable = True

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class ZendeskAuthError(ZendeskError):
    """401/403 or ``invalid_grant``: the credential was revoked or lacks a scope. Not retryable."""

    code = "ZENDESK_AUTH_REVOKED"
    retryable = False


class ZendeskRateLimited(ZendeskError):
    code = "ZENDESK_RATE_LIMITED"

    def __init__(self, retry_after: int) -> None:
        super().__init__("Zendesk is rate-limiting requests.", status=429)
        self.retry_after = max(1, min(retry_after, 3600))


class ZendeskNotFound(ZendeskError):
    code = "ZENDESK_NOT_FOUND"
    retryable = False


@dataclass(frozen=True, slots=True)
class TokenSet:
    access_token: str
    refresh_token: str | None
    expires_at: datetime | None
    scopes: tuple[str, ...]


def pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def scopes_for(write_enabled: bool) -> tuple[str, ...]:
    return READ_SCOPES + (WRITE_SCOPES if write_enabled else ())


class ZendeskClient:
    def __init__(
        self,
        subdomain: str,
        *,
        client_id: str,
        client_secret: str,
        http: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        if not SUBDOMAIN.match(subdomain):
            raise ValueError("invalid Zendesk subdomain")
        self.base = f"https://{subdomain}.zendesk.com"
        self._client_id = client_id
        self._client_secret = client_secret
        self._http = http or httpx.Client(timeout=timeout, follow_redirects=False)

    # ---------------------------------------------------------------- OAuth
    def authorize_url(
        self, *, redirect_uri: str, state: str, code_verifier: str, scopes: tuple[str, ...]
    ) -> str:
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self._client_id,
                "redirect_uri": redirect_uri,
                "scope": " ".join(scopes),
                "state": state,
                "code_challenge": pkce_challenge(code_verifier),
                "code_challenge_method": "S256",
            }
        )
        return f"{self.base}/oauth/authorizations/new?{query}"

    def _token_request(self, payload: dict[str, Any]) -> TokenSet:
        response = self._send("POST", "/oauth/tokens", json=payload, token=None)
        data = self._json(response)
        access = data.get("access_token")
        if not isinstance(access, str) or not access:
            raise ZendeskError("Zendesk did not return an access token.")
        expires_in = data.get("expires_in")
        expires_at = (
            datetime.now(UTC) + timedelta(seconds=int(expires_in))
            if isinstance(expires_in, int | float) and expires_in > 0
            else None
        )
        refresh = data.get("refresh_token")
        scope = data.get("scope")
        return TokenSet(
            access_token=access,
            refresh_token=refresh if isinstance(refresh, str) and refresh else None,
            expires_at=expires_at,
            scopes=tuple(scope.split()) if isinstance(scope, str) else (),
        )

    def exchange_code(self, *, code: str, redirect_uri: str, code_verifier: str) -> TokenSet:
        return self._token_request(
            {
                "grant_type": "authorization_code",
                "code": code,
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            }
        )

    def refresh(self, refresh_token: str) -> TokenSet:
        return self._token_request(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            }
        )

    def revoke(self, access_token: str) -> None:
        self._send("DELETE", "/api/v2/oauth/tokens/current.json", token=access_token)

    # ---------------------------------------------------------------- reads
    def me(self, access_token: str) -> dict[str, Any]:
        data = self._json(self._send("GET", "/api/v2/users/me.json", token=access_token))
        user = data.get("user")
        return user if isinstance(user, dict) else {}

    def incremental_tickets(
        self, access_token: str, *, cursor: str | None, start_time: int = 0
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"cursor": cursor} if cursor else {"start_time": start_time}
        return self._json(
            self._send(
                "GET", "/api/v2/incremental/tickets/cursor.json", token=access_token, params=params
            )
        )

    def show_many(self, access_token: str, resource: str, ids: list[int]) -> list[dict[str, Any]]:
        if not ids or resource not in ("users", "organizations"):
            return []
        data = self._json(
            self._send(
                "GET",
                f"/api/v2/{resource}/show_many.json",
                token=access_token,
                params={"ids": ",".join(str(i) for i in ids[:100])},
            )
        )
        rows = data.get(resource)
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    def ticket_comments(
        self, access_token: str, ticket_id: int, *, max_pages: int = 3
    ) -> list[dict[str, Any]]:
        comments: list[dict[str, Any]] = []
        params: dict[str, Any] = {"page[size]": 100}
        path = f"/api/v2/tickets/{int(ticket_id)}/comments.json"
        for _ in range(max_pages):
            data = self._json(self._send("GET", path, token=access_token, params=params))
            comments.extend(c for c in data.get("comments") or [] if isinstance(c, dict))
            meta = data.get("meta") or {}
            if not meta.get("has_more") or not meta.get("after_cursor"):
                break
            params = {"page[size]": 100, "page[after]": meta["after_cursor"]}
        return comments

    # ---------------------------------------------------------------- the one write (D-3)
    def add_private_note(self, access_token: str, ticket_id: str, body: str) -> str | None:
        """Add an *internal* (``public: false``) comment. Never a customer-visible reply."""
        data = self._json(
            self._send(
                "PUT",
                f"/api/v2/tickets/{int(ticket_id)}.json",
                token=access_token,
                json={"ticket": {"comment": {"body": body, "public": False}}},
            )
        )
        audit = data.get("audit") or {}
        ref = audit.get("id") if isinstance(audit, dict) else None
        return str(ref) if ref is not None else None

    # ---------------------------------------------------------------- transport
    def _send(
        self,
        method: str,
        path: str,
        *,
        token: str | None,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> httpx.Response:
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._http.request(
                method, f"{self.base}{path}", params=params, json=json, headers=headers
            )
        except httpx.TimeoutException:
            raise ZendeskError("Zendesk did not respond in time.") from None
        except httpx.HTTPError:
            raise ZendeskError("Zendesk could not be reached.") from None
        status = response.status_code
        if status == 429:
            try:
                retry_after = int(float(response.headers.get("Retry-After", "60")))
            except ValueError:
                retry_after = 60
            raise ZendeskRateLimited(retry_after)
        if status in (401, 403):
            raise ZendeskAuthError(
                "Zendesk refused the stored credential (revoked or missing a scope).", status=status
            )
        if status == 400 and path == "/oauth/tokens":
            raise ZendeskAuthError(
                "Zendesk rejected the authorization code or refresh token.", status=400
            )
        if status == 404:
            raise ZendeskNotFound("The Zendesk resource was not found.", status=404)
        if status >= 400:
            err = ZendeskError(f"Zendesk answered HTTP {status}.", status=status)
            err.retryable = status >= 500
            raise err
        return response

    @staticmethod
    def _json(response: httpx.Response) -> dict[str, Any]:
        if response.status_code == 204 or not response.content:
            return {}
        try:
            data = response.json()
        except ValueError:
            raise ZendeskError("Zendesk returned an unreadable response.") from None
        return data if isinstance(data, dict) else {}
