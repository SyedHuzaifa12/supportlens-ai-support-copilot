"""Supabase JWT verification, JWKS caching, the per-subject limiter and the auth configuration rules.

No network: tokens are signed with throwaway local keys (tests/support/supabase_tokens.py).
"""

from __future__ import annotations

import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import AuthProviderUnavailableError, UnauthenticatedError
from app.core.rate_limit import SlidingWindowLimiter
from app.services.supabase_auth import (
    CachedJWKS,
    SupabaseTokenVerifier,
    VerifiedToken,
    bearer_token,
)
from tests.support.supabase_tokens import (
    AUDIENCE,
    DROP,
    EC_KID,
    ISSUER,
    RSA_KID,
    SUPABASE_URL,
    StaticKeys,
    TokenFactory,
)

GOOD_DB = "postgresql+psycopg://u:p@h:5432/db"


@pytest.fixture(scope="module")
def factory() -> TokenFactory:
    return TokenFactory()


@pytest.fixture(scope="module")
def verifier(factory: TokenFactory) -> SupabaseTokenVerifier:
    return SupabaseTokenVerifier(
        issuer=ISSUER, audience=AUDIENCE, keys=StaticKeys(factory.jwks()), leeway_seconds=30
    )


def rejected(verifier: SupabaseTokenVerifier, token: str) -> UnauthenticatedError:
    with pytest.raises(UnauthenticatedError) as info:
        verifier.verify(token)
    return info.value


# -- accepted tokens -------------------------------------------------------------------------------------
def test_a_valid_anonymous_es256_token_is_accepted(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    result = verifier.verify(factory.token(sub="11111111-1111-1111-1111-111111111111"))
    assert result == VerifiedToken(
        subject="11111111-1111-1111-1111-111111111111", is_anonymous=True
    )


def test_a_permanent_user_token_is_accepted_and_not_anonymous(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    assert verifier.verify(factory.token(is_anonymous=False)).is_anonymous is False
    assert verifier.verify(factory.token(is_anonymous=DROP)).is_anonymous is False


def test_rs256_keys_are_supported(factory: TokenFactory, verifier: SupabaseTokenVerifier) -> None:
    assert verifier.verify(factory.token(alg="RS256", kid=RSA_KID)).subject


def test_is_anonymous_must_be_a_real_boolean(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    assert verifier.verify(factory.token(is_anonymous="true")).is_anonymous is False


def test_clock_skew_within_leeway_is_tolerated(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    assert verifier.verify(factory.token(exp=int(time.time()) - 10)).subject


# -- missing / malformed -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "header", [None, "", "Basic abc", "Bearer", "Bearer  ", "Bearer a b", "abc"]
)
def test_missing_or_malformed_authorization_headers_are_401(header: str | None) -> None:
    with pytest.raises(UnauthenticatedError):
        bearer_token(header)


def test_bearer_scheme_is_case_insensitive() -> None:
    assert bearer_token("bearer abc.def.ghi") == "abc.def.ghi"


@pytest.mark.parametrize(
    "token", ["", "abc", "a.b", "a.b.c", "x" * 9000, "eyJhbGciOiJFUzI1NiJ9.e30.sig.extra"]
)
def test_malformed_tokens_are_401(verifier: SupabaseTokenVerifier, token: str) -> None:
    rejected(verifier, token)


# -- signature and algorithm ---------------------------------------------------------------------------
def test_a_token_signed_by_another_key_with_a_known_kid_is_401(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    forger = ec.generate_private_key(ec.SECP256R1())
    rejected(verifier, factory.token(key=forger))


def test_a_tampered_payload_is_401(factory: TokenFactory, verifier: SupabaseTokenVerifier) -> None:
    header, _, sig = factory.token().split(".")
    other_payload = factory.token(sub="attacker").split(".")[1]
    rejected(verifier, f"{header}.{other_payload}.{sig}")


def test_hs256_tokens_are_refused_even_with_a_known_kid(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    token = jwt.encode(factory.claims(), "x" * 32, algorithm="HS256", headers={"kid": EC_KID})
    rejected(verifier, token)


def test_alg_none_is_refused(factory: TokenFactory, verifier: SupabaseTokenVerifier) -> None:
    token = jwt.encode(factory.claims(), None, algorithm="none", headers={"kid": EC_KID})
    rejected(verifier, token)


def test_header_algorithm_must_match_the_selected_key(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    # RS256 header pointing at the EC key's kid (algorithm confusion attempt)
    rejected(verifier, factory.token(alg="RS256", kid=EC_KID))


def test_unknown_or_missing_kid_is_401(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    rejected(verifier, factory.token(kid="not-a-known-key"))
    rejected(verifier, factory.token(kid=None))


def test_unreachable_signing_keys_fail_closed_with_503(factory: TokenFactory) -> None:
    down = SupabaseTokenVerifier(
        issuer=ISSUER, audience=AUDIENCE, keys=StaticKeys(None, unavailable=True)
    )
    with pytest.raises(AuthProviderUnavailableError):
        down.verify(factory.token())


# -- claims ----------------------------------------------------------------------------------------------
def test_an_expired_token_is_401(factory: TokenFactory, verifier: SupabaseTokenVerifier) -> None:
    err = rejected(verifier, factory.token(exp=int(time.time()) - 120))
    assert "expired" in err.message


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://evil.supabase.co/auth/v1"},
        {"iss": SUPABASE_URL},  # issuer without /auth/v1
        {"aud": "anon"},
        {"aud": "service_role"},
        {"sub": DROP},
        {"sub": ""},
        {"sub": "   "},
        {"sub": "x" * 200},
        {"exp": DROP},
        {"iat": DROP},
        {"iss": DROP},
        {"aud": DROP},
        {"role": "anon"},
        {"role": "service_role"},
        {"role": DROP},
        {"nbf": int(time.time()) + 3600},
    ],
    ids=lambda o: ",".join(f"{k}={'DROP' if v is DROP else v}" for k, v in o.items())[:40],
)
def test_wrong_or_missing_claims_are_401(
    factory: TokenFactory, verifier: SupabaseTokenVerifier, overrides: dict[str, Any]
) -> None:
    rejected(verifier, factory.token(**overrides))


def test_client_supplied_role_or_tenant_claims_grant_nothing(
    factory: TokenFactory, verifier: SupabaseTokenVerifier
) -> None:
    # metadata a user could set on themselves never reaches the result
    token = factory.token(
        user_metadata={"role": "support_admin", "tenant_id": "tenant_orbit"},
        app_metadata={"provider": "anonymous"},
        tenant_id="tenant_orbit",
        is_admin=True,
    )
    result = verifier.verify(token)
    # Phase 5: the verified ``email`` claim is carried too (invitation matching), nothing else
    assert set(VerifiedToken.__slots__) == {"subject", "is_anonymous", "email"}
    assert result.is_anonymous is True
    assert not hasattr(result, "role") and not hasattr(result, "tenant_id")


# -- JWKS cache ------------------------------------------------------------------------------------------
class FakeFetch:
    def __init__(self, jwks: dict[str, Any]) -> None:
        self.jwks = jwks
        self.calls = 0
        self.fail = False

    def __call__(self, url: str, timeout: float) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise OSError("network down")
        return self.jwks


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_cache(fetch: FakeFetch, clock: Clock) -> CachedJWKS:
    return CachedJWKS(
        "https://x/jwks", cache_seconds=600, min_refresh_seconds=30, fetch=fetch, clock=clock
    )


def test_jwks_is_fetched_once_and_cached(factory: TokenFactory) -> None:
    fetch, clock = FakeFetch(factory.jwks()), Clock()
    cache = make_cache(fetch, clock)
    for _ in range(20):
        assert cache.signing_key(EC_KID).key_id == EC_KID
    assert fetch.calls == 1
    clock.now += 601  # cache expiry triggers one refresh
    cache.signing_key(EC_KID)
    assert fetch.calls == 2


def test_unknown_kids_cannot_force_a_refetch_storm(factory: TokenFactory) -> None:
    fetch, clock = FakeFetch(factory.jwks()), Clock()
    cache = make_cache(fetch, clock)
    cache.signing_key(EC_KID)
    for i in range(50):
        with pytest.raises(jwt.exceptions.PyJWKClientError):
            cache.signing_key(f"random-{i}")
    assert fetch.calls == 1  # within min_refresh_seconds: no re-fetch at all
    clock.now += 31
    with pytest.raises(jwt.exceptions.PyJWKClientError):
        cache.signing_key("random-late")
    assert fetch.calls == 2  # one rotation check, then rate-limited again


def test_a_failed_first_fetch_fails_closed_and_backs_off(factory: TokenFactory) -> None:
    fetch, clock = FakeFetch(factory.jwks()), Clock()
    fetch.fail = True
    cache = make_cache(fetch, clock)
    for _ in range(5):
        with pytest.raises(jwt.exceptions.PyJWKClientConnectionError):
            cache.signing_key(EC_KID)
    assert fetch.calls == 1
    fetch.fail = False
    clock.now += 31
    assert cache.signing_key(EC_KID).key_id == EC_KID


def test_a_failed_refresh_keeps_the_last_good_keys(factory: TokenFactory) -> None:
    fetch, clock = FakeFetch(factory.jwks()), Clock()
    cache = make_cache(fetch, clock)
    cache.signing_key(EC_KID)
    fetch.fail = True
    clock.now += 601
    assert cache.signing_key(EC_KID).key_id == EC_KID


def test_an_empty_or_garbage_jwks_is_unavailable_not_permissive() -> None:
    for doc in ({"keys": []}, {"nope": 1}):
        cache = make_cache(FakeFetch(doc), Clock())
        with pytest.raises(jwt.exceptions.PyJWKClientConnectionError):
            cache.signing_key(EC_KID)


# -- limiter ---------------------------------------------------------------------------------------------
def test_limiter_allows_the_limit_then_reports_retry_after() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(3, window_seconds=60, clock=clock)
    assert [limiter.hit("a") for _ in range(3)] == [None, None, None]
    retry = limiter.hit("a")
    assert retry is not None and 1 <= retry <= 60
    assert limiter.hit("b") is None  # independent per subject
    clock.now += 61
    assert limiter.hit("a") is None


def test_limiter_memory_is_bounded() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(5, window_seconds=60, max_keys=100, clock=clock)
    for i in range(1000):
        limiter.hit(f"k{i}")
        clock.now += 0.001
    assert len(limiter._hits) <= 100


# -- configuration rules ---------------------------------------------------------------------------------
def build(**overrides: object) -> Settings:
    return Settings(_env_file=None, database_url=GOOD_DB, **overrides)  # type: ignore[arg-type,call-arg]


@pytest.mark.parametrize("env", ["demo", "production"])
def test_public_environments_require_supabase_auth(env: str) -> None:
    with pytest.raises(ValidationError, match="AUTH_MODE must be 'supabase'"):
        build(app_env=env, demo_auth_mode=False)
    s = build(
        app_env=env,
        demo_auth_mode=False,
        auth_mode="supabase",
        supabase_url=SUPABASE_URL,
        document_url_signing_key="k" * 32,
    )
    assert s.auth_mode == "supabase"


def test_production_still_refuses_the_demo_flag_even_with_supabase() -> None:
    with pytest.raises(ValidationError, match="DEMO_AUTH_MODE"):
        build(app_env="production", auth_mode="supabase", supabase_url=SUPABASE_URL)


def test_supabase_mode_requires_a_url_and_https_in_public_environments() -> None:
    with pytest.raises(ValidationError, match="SUPABASE_URL"):
        build(auth_mode="supabase")
    with pytest.raises(ValidationError, match="https"):
        build(app_env="demo", auth_mode="supabase", supabase_url="http://testproject.supabase.co")
    # a local Supabase stack over http is fine for development
    assert build(auth_mode="supabase", supabase_url="http://127.0.0.1:54321").supabase_url


@pytest.mark.parametrize(
    "bad",
    [
        "https://testproject.supabase.co/auth/v1",
        "https://*.supabase.co",
        "testproject.supabase.co",
        "https://testproject.supabase.co?x=1",
    ],
)
def test_supabase_url_must_be_a_bare_origin(bad: str) -> None:
    with pytest.raises(ValidationError, match="SUPABASE_URL"):
        build(auth_mode="supabase", supabase_url=bad)


def test_issuer_and_jwks_url_are_derived_from_the_project_url() -> None:
    s = build(auth_mode="supabase", supabase_url=f"{SUPABASE_URL}/")
    assert s.supabase_url == SUPABASE_URL
    assert s.supabase_issuer == ISSUER
    assert s.supabase_jwks_url == f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json"


def test_development_defaults_keep_the_demo_header() -> None:
    s = build()
    assert (s.app_env, s.auth_mode) == ("development", "demo_header")
