"""Locally generated Supabase-shaped tokens for auth tests (throwaway keys; no network, no secrets).

``TokenFactory`` holds an EC P-256 and an RSA signing key, publishes them as a JWKS dictionary (what
``<SUPABASE_URL>/auth/v1/.well-known/jwks.json`` returns) and mints access tokens with Supabase's claim
layout. Each test can then break exactly one property of an otherwise valid token.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt import PyJWK, PyJWKSet
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError

SUPABASE_URL = "https://testproject.supabase.co"
ISSUER = f"{SUPABASE_URL}/auth/v1"
AUDIENCE = "authenticated"
EC_KID = "test-ec-key"
RSA_KID = "test-rsa-key"


def _public_jwk(public_key: Any, kid: str, alg: str) -> dict[str, Any]:
    algo = ECAlgorithm if alg == "ES256" else RSAAlgorithm
    data: dict[str, Any] = json.loads(algo.to_jwk(public_key))
    data.update(kid=kid, alg=alg, use="sig")
    return data


@dataclass
class TokenFactory:
    ec_key: ec.EllipticCurvePrivateKey = field(
        default_factory=lambda: ec.generate_private_key(ec.SECP256R1())
    )
    rsa_key: rsa.RSAPrivateKey = field(
        default_factory=lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048)
    )

    def jwks(self) -> dict[str, Any]:
        return {
            "keys": [
                _public_jwk(self.ec_key.public_key(), EC_KID, "ES256"),
                _public_jwk(self.rsa_key.public_key(), RSA_KID, "RS256"),
            ]
        }

    def claims(self, **overrides: Any) -> dict[str, Any]:
        now = int(time.time())
        base: dict[str, Any] = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": str(uuid.uuid4()),
            "exp": now + 3600,
            "iat": now,
            "role": "authenticated",
            "aal": "aal1",
            "session_id": str(uuid.uuid4()),
            "is_anonymous": True,
        }
        base.update(overrides)
        return {k: v for k, v in base.items() if v is not _DROP}

    def token(
        self,
        *,
        alg: str = "ES256",
        kid: str | None = EC_KID,
        key: Any = None,
        headers: dict[str, Any] | None = None,
        **claim_overrides: Any,
    ) -> str:
        signing_key = key
        if signing_key is None:
            signing_key = self.rsa_key if alg.startswith("RS") else self.ec_key
        hdr = dict(headers or {})
        if kid is not None:
            hdr["kid"] = kid
        return jwt.encode(self.claims(**claim_overrides), signing_key, algorithm=alg, headers=hdr)


#: Sentinel: pass ``sub=DROP`` (etc.) to omit a claim entirely.
_DROP: Any = object()
DROP = _DROP


class StaticKeys:
    """A :class:`~app.services.supabase_auth.SigningKeySource` over a fixed JWKS (or an outage)."""

    def __init__(self, jwks: dict[str, Any] | None, *, unavailable: bool = False) -> None:
        self._keys: dict[str, PyJWK] = (
            {k.key_id: k for k in PyJWKSet.from_dict(jwks).keys if k.key_id} if jwks else {}
        )
        self._unavailable = unavailable

    def signing_key(self, kid: str) -> PyJWK:
        if self._unavailable:
            raise PyJWKClientConnectionError("down")
        try:
            return self._keys[kid]
        except KeyError:
            raise PyJWKClientError("unknown kid") from None
