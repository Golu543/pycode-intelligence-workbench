"""Authentication contract tests for issue #54.

Covers token verification (signature, issuer, audience, expiry, not-before,
algorithm), missing/invalid configuration failing closed, stable
``(issuer, subject)`` identity resolution and the restricted local development
identity mode.
"""

import pytest
import jwt
from fastapi.testclient import TestClient

from app.core.auth import (
    AuthConfig,
    AuthConfigurationError,
    load_auth_config,
    verify_access_token,
    InvalidCredentialsError,
)
from app.core.config import Settings, settings
from app.db.database import SessionLocal
from app.core.auth import get_or_create_user
from app.main import app

from auth_test_utils import (
    TEST_AUDIENCE,
    TEST_ISSUER,
    TEST_JWKS,
    TEST_PRIVATE_KEY,
    _build_key_material,
    bearer,
    make_token,
    oidc_config,  # noqa: F401 - fixture re-export
)


def test_missing_authorization_header_is_rejected(client: TestClient, oidc_config):
    response = client.get("/api/history")

    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate", "").startswith("Bearer")


def test_non_bearer_scheme_is_rejected(client: TestClient, oidc_config):
    response = client.get("/api/history", headers={"Authorization": "Basic dXNlcjpwYXNz"})

    assert response.status_code == 401


def test_valid_token_is_accepted(client: TestClient, oidc_config):
    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 200
    assert response.json()["items"] == []


def test_invalid_signature_is_rejected(client: TestClient, oidc_config):
    other_key, _ = _build_key_material()

    response = client.get(
        "/api/history",
        headers=bearer(make_token(sub="user-a", key=other_key)),
    )

    assert response.status_code == 401


def test_garbage_token_is_rejected(client: TestClient, oidc_config):
    response = client.get("/api/history", headers=bearer("not-a-jwt"))

    assert response.status_code == 401


def test_wrong_issuer_is_rejected(client: TestClient, oidc_config):
    response = client.get(
        "/api/history",
        headers=bearer(make_token(sub="user-a", iss="https://evil.example")),
    )

    assert response.status_code == 401


def test_wrong_audience_is_rejected(client: TestClient, oidc_config):
    """An ID token carries the client id as audience and must not be accepted."""

    response = client.get(
        "/api/history",
        headers=bearer(make_token(sub="user-a", aud="https://client-id.example")),
    )

    assert response.status_code == 401


def test_expired_token_is_rejected(client: TestClient, oidc_config):
    response = client.get(
        "/api/history",
        headers=bearer(make_token(sub="user-a", expires_in=-60)),
    )

    assert response.status_code == 401


def test_not_yet_valid_token_is_rejected(client: TestClient, oidc_config):
    response = client.get(
        "/api/history",
        headers=bearer(make_token(sub="user-a", not_before_in=120)),
    )

    assert response.status_code == 401


def test_unsupported_signing_algorithm_is_rejected(client: TestClient, oidc_config):
    """HS256 tokens must not be accepted against an asymmetric JWKS."""

    token = jwt.encode(
        {
            "iss": TEST_ISSUER,
            "sub": "user-a",
            "aud": TEST_AUDIENCE,
            "exp": 2_000_000_000,
        },
        "shared-secret",
        algorithm="HS256",
        headers={"kid": "test-signing-key"},
    )

    response = client.get("/api/history", headers=bearer(token))

    assert response.status_code == 401


def test_token_without_subject_is_rejected(client: TestClient, oidc_config):
    token = jwt.encode(
        {
            "iss": TEST_ISSUER,
            "aud": TEST_AUDIENCE,
            "exp": 2_000_000_000,
        },
        TEST_PRIVATE_KEY,
        algorithm="RS256",
        headers={"kid": "test-signing-key"},
    )

    response = client.get("/api/history", headers=bearer(token))

    assert response.status_code == 401


def test_required_access_token_claim_is_enforced():
    """A provider-specific marker can exclude ID tokens explicitly."""

    config = AuthConfig(
        mode="oidc",
        issuer=TEST_ISSUER,
        audience=TEST_AUDIENCE,
        algorithms=("RS256",),
        jwks=TEST_JWKS,
        required_claim="token_use",
        required_value="access",
    )

    id_token = make_token(sub="user-a", token_use="id")
    with pytest.raises(InvalidCredentialsError):
        verify_access_token(id_token, config)

    access_token = make_token(sub="user-a", token_use="access")
    claims = verify_access_token(access_token, config)
    assert claims["sub"] == "user-a"


def test_identity_is_stable_across_tokens_for_same_subject(client: TestClient, oidc_config):
    first = client.post(
        "/api/analyze",
        json={"title": "Owned", "code": "def f():\n    return 1\n"},
        headers=bearer(make_token(sub="stable-user")),
    )
    assert first.status_code == 200
    submission_id = first.json()["submission_id"]

    second = client.get("/api/history", headers=bearer(make_token(sub="stable-user")))
    assert second.status_code == 200
    assert [item["submission_id"] for item in second.json()["items"]] == [submission_id]


def test_same_subject_with_different_issuers_resolves_to_distinct_users():
    first = SessionLocal()
    try:
        user_one = get_or_create_user(first, issuer="https://issuer-one.example", subject="shared-sub")
        user_two = get_or_create_user(first, issuer="https://issuer-two.example", subject="shared-sub")
        assert user_one.id != user_two.id
    finally:
        first.close()


def test_email_is_not_an_identity_key(client: TestClient, oidc_config):
    """Two subjects claiming the same email remain separate users."""

    first = client.post(
        "/api/analyze",
        json={"title": "A", "code": "def a():\n    return 1\n"},
        headers=bearer(make_token(sub="subject-a", email="shared@example.com")),
    )
    assert first.status_code == 200
    first_id = first.json()["submission_id"]

    second = client.get(
        "/api/history",
        headers=bearer(make_token(sub="subject-b", email="shared@example.com")),
    )
    assert second.status_code == 200
    assert second.json()["items"] == []
    assert first_id  # record exists but is not visible to subject-b


def test_missing_production_configuration_fails_closed(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "AUTH_MODE", "oidc")
    monkeypatch.setattr(settings, "OIDC_ISSUER", None)
    monkeypatch.setattr(settings, "OIDC_AUDIENCE", None)

    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 503


def test_symmetric_algorithm_configuration_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "oidc")
    monkeypatch.setattr(settings, "OIDC_ISSUER", TEST_ISSUER)
    monkeypatch.setattr(settings, "OIDC_AUDIENCE", TEST_AUDIENCE)
    monkeypatch.setattr(settings, "OIDC_ALGORITHMS", ["HS256"])

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_development_mode_requires_explicit_development_environment(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "development")
    monkeypatch.setattr(settings, "APP_ENV", "production")

    response = client.get("/api/history")

    assert response.status_code == 503


def test_development_mode_is_disabled_by_default(monkeypatch):
    for name in ("APP_ENV", "AUTH_MODE", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)

    defaults = Settings(_env_file=None)

    assert defaults.APP_ENV == "production"
    assert defaults.AUTH_MODE == "oidc"


def test_development_mode_works_in_development_environment(client: TestClient):
    response = client.get("/api/history")

    assert response.status_code == 200


def test_development_mode_ignores_client_supplied_identity(client: TestClient):
    """Headers and body fields cannot select a development identity."""

    response = client.post(
        "/api/analyze",
        json={
            "title": "Spoof attempt",
            "code": "def f():\n    return 1\n",
            "user_id": "attacker-supplied-user",
        },
        headers={"X-User-Id": "attacker-supplied-user", "X-User": "attacker-supplied-user"},
    )

    assert response.status_code == 200
    submission_id = response.json()["submission_id"]
    assert submission_id

    assert [item["submission_id"] for item in client.get("/api/history").json()["items"]] == [submission_id]


def test_development_mode_never_falls_back_when_oidc_is_misconfigured(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "oidc")
    monkeypatch.setattr(settings, "APP_ENV", "development")
    monkeypatch.setattr(settings, "OIDC_ISSUER", None)
    monkeypatch.setattr(settings, "OIDC_AUDIENCE", None)

    response = client.get("/api/history")

    assert response.status_code == 503


def test_invalid_auth_mode_fails_closed(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "disabled")
    monkeypatch.setattr(settings, "APP_ENV", "development")

    response = client.get("/api/history")

    assert response.status_code == 503


def test_jwks_are_loaded_from_static_configuration():
    """The verifier accepts keys from OIDC_JWKS_JSON without network access."""

    import json as _json

    token = make_token(sub="static-jwks-user")
    config = AuthConfig(
        mode="oidc",
        issuer=TEST_ISSUER,
        audience=TEST_AUDIENCE,
        algorithms=("RS256",),
        jwks=_json.loads(_json.dumps(TEST_JWKS)),
    )

    assert verify_access_token(token, config)["sub"] == "static-jwks-user"
