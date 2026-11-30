"""Supabase Auth access-token verification (``AUTH_MODE=supabase``).

Every protected request must carry ``Authorization: Bearer <access token>`` issued by the configured
Supabase project. The token is verified here, on the server, before anything else happens:

* **Signature** - asymmetric only (``ES256`` / ``RS256``), with a public key from the project's
  JWKS (``<SUPABASE_URL>/auth/v1/.well-known/jwks.json``) selected by the token's ``kid``.
  Symmetric ``HS256`` tokens (the legacy shared-secret scheme, and the legacy ``anon`` /
  ``service_role`` API keys) are refused, so no shared secret ever has to reach this service.
* **Algorithm pinning** - the header ``alg`` must be allowed *and* equal the selected key's
  algorithm (no algorithm confusion).
* **Claims** - ``exp``, ``iat``, ``iss``, ``aud`` and ``sub`` are required; issuer and audience must
  match the configuration; ``role`` must be ``authenticated`` (this rejects API keys used as bearer
  tokens). ``is_anonymous`` is read from the *verified* claims and is a policy signal only.
* **Fail closed** - any problem is a ``401``; if the signing keys cannot be fetched at all the
  request is refused with ``503 AUTH_PROVIDER_UNAVAILABLE`` (never accepted).

The JWKS is cached and re-fetched at most every ``min_refresh_seconds`` when an unknown ``kid``
shows up, so random ``kid`` values cannot make this service hammer the identity provider.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import jwt
from jwt import PyJWK, PyJWKSet
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError, PyJWKSetError

from app.core.exceptions import AuthProviderUnavailableError, UnauthenticatedError
from app.core.logging import get_logger

log = get_logger(__name__)

ALLOWED_ALGORITHMS = frozenset({"ES256", "RS256"})
REQUIRED_CLAIMS = ("exp", "iat", "iss", "aud", "sub")
#: Supabase puts ``role: authenticated`` in user access tokens (anonymous users included).
REQUIRED_ROLE_CLAIM = "authenticated"
#: Real Supabase access tokens are well under this; anything larger is refused unparsed.
MAX_TOKEN_CHARS = 8192

_INVALID = "The access token is invalid. Sign in again."


@dataclass(frozen=True, slots=True)
class VerifiedToken:
    """Claims taken from a token whose signature, issuer, audience and expiry were verified."""

    subject: str
    is_anonymous: bool
    #: Verified ``email`` claim (lower-cased); ``None`` when absent (anonymous users have none).
    email: str | None = None


class SigningKeySource(Protocol):
    def signing_key(self, kid: str) -> PyJWK: ...


def _default_fetch(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(  # noqa: S310 - https URL built from validated settings
        url, headers={"Accept": "application/json", "User-Agent": "supportlens-api"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        data = json.loads(response.read(256_000).decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JWKS document is not a JSON object")
    return data


class CachedJWKS:
    """Thread-safe JWKS cache with a bounded refresh rate."""

    def __init__(
        self,
        url: str,
        *,
        cache_seconds: int = 600,
        min_refresh_seconds: float = 30.0,
        timeout_seconds: float = 5.0,
        fetch: Callable[[str, float], dict[str, Any]] = _default_fetch,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = url
        self._cache_seconds = cache_seconds
        self._min_refresh = min_refresh_seconds
        self._timeout = timeout_seconds
        self._fetch = fetch
        self._clock = clock
        self._lock = threading.Lock()
        self._keys: dict[str, PyJWK] = {}
        self._fetched_at: float | None = None

    def _refresh(self) -> None:
        """Fetch the JWKS. On failure keep the last good keys; raise only if there are none."""
        try:
            document = self._fetch(self._url, self._timeout)
            keyset = PyJWKSet.from_dict(document)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, PyJWKSetError) as exc:
            self._fetched_at = self._clock()  # back off: no re-fetch on every request
            log.warning("jwks_fetch_failed", error_class=type(exc).__name__)
            if not self._keys:
                raise PyJWKClientConnectionError("signing keys unavailable") from exc
            return
        keys = {k.key_id: k for k in keyset.keys if k.key_id}
        self._fetched_at = self._clock()
        if keys:
            self._keys = keys
        log.info("jwks_refreshed", keys=len(keys))
        if not self._keys:
            raise PyJWKClientConnectionError("the JWKS holds no usable signing keys")

    def _age(self) -> float | None:
        return None if self._fetched_at is None else self._clock() - self._fetched_at

    def signing_key(self, kid: str) -> PyJWK:
        with self._lock:
            age = self._age()
            if age is None or (self._keys and age >= self._cache_seconds):
                self._refresh()
            elif not self._keys:
                if age < self._min_refresh:
                    raise PyJWKClientConnectionError("signing keys unavailable")
                self._refresh()
            key = self._keys.get(kid)
            if key is None and (self._age() or 0.0) >= self._min_refresh:
                self._refresh()  # the project may have rotated its keys
                key = self._keys.get(kid)
            if key is None:
                raise PyJWKClientError("no signing key matches the token")
            return key


class SupabaseTokenVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        keys: SigningKeySource,
        leeway_seconds: int = 30,
    ) -> None:
        self._issuer = issuer
        self._audience = audience
        self._keys = keys
        self._leeway = leeway_seconds

    def verify(self, token: str) -> VerifiedToken:
        if not token or len(token) > MAX_TOKEN_CHARS or token.count(".") != 2:
            raise UnauthenticatedError(_INVALID)
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError:
            raise UnauthenticatedError(_INVALID) from None
        alg = header.get("alg")
        kid = header.get("kid")
        if alg not in ALLOWED_ALGORITHMS or not isinstance(kid, str) or not kid:
            raise UnauthenticatedError(_INVALID)
        try:
            key = self._keys.signing_key(kid)
        except PyJWKClientConnectionError:
            raise AuthProviderUnavailableError(
                "Sign-in cannot be verified right now. Try again shortly."
            ) from None
        except PyJWKClientError:
            raise UnauthenticatedError(_INVALID) from None
        if key.algorithm_name != alg:
            raise UnauthenticatedError(_INVALID)
        try:
            claims = jwt.decode(
                token,
                key=key.key,
                algorithms=[alg],
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": list(REQUIRED_CLAIMS)},
            )
        except jwt.ExpiredSignatureError:
            raise UnauthenticatedError("Your session has expired. Sign in again.") from None
        except jwt.InvalidTokenError:
            raise UnauthenticatedError(_INVALID) from None
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.strip() or len(subject) > 128:
            raise UnauthenticatedError(_INVALID)
        if claims.get("role") != REQUIRED_ROLE_CLAIM:
            raise UnauthenticatedError(_INVALID)
        raw_email = claims.get("email")
        email = (
            raw_email.strip().lower()
            if isinstance(raw_email, str) and 0 < len(raw_email.strip()) <= 320
            else None
        )
        return VerifiedToken(
            subject=subject, is_anonymous=claims.get("is_anonymous") is True, email=email
        )


def bearer_token(authorization: str | None) -> str:
    """The token of an ``Authorization: Bearer <token>`` header, or a 401."""
    if not authorization:
        raise UnauthenticatedError("Sign in to the demo to continue.")
    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token or " " in token:
        raise UnauthenticatedError(_INVALID)
    return token
