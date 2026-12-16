"""Shared helpers for authentication tests.

Test signing material is generated in-process: no test depends on a real
identity provider, and no private key is committed.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.core.auth import AuthConfig, get_auth_config
from app.main import app

TEST_ISSUER = "https://issuer.test.example"
TEST_AUDIENCE = "https://api.test.example"
TEST_KID = "test-signing-key"


def _build_key_material():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk.update({"kid": TEST_KID, "alg": "RS256", "use": "sig"})
    return private_key, {"keys": [public_jwk]}


TEST_PRIVATE_KEY, TEST_JWKS = _build_key_material()


def make_token(
    sub: str = "user-a",
    iss: str = TEST_ISSUER,
    aud: str = TEST_AUDIENCE,
    expires_in: int = 300,
    not_before_in: int | None = None,
    algorithm: str = "RS256",
    key=None,
    kid: str | None = TEST_KID,
    **claims,
) -> str:
    """Create a signed test access token."""

    now = datetime.now(timezone.utc)
    payload = {
        "iss": iss,
        "sub": sub,
        "aud": aud,
        "iat": now,
        "exp": now + timedelta(seconds=expires_in),
        **claims,
    }
    if not_before_in is not None:
        payload["nbf"] = now + timedelta(seconds=not_before_in)

    headers = {"kid": kid} if kid else None
    signing_key = key if key is not None else TEST_PRIVATE_KEY
    return jwt.encode(payload, signing_key, algorithm=algorithm, headers=headers)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def oidc_config():
    """Install a validated OIDC configuration backed by the test signing key."""

    config = AuthConfig(
        mode="oidc",
        issuer=TEST_ISSUER,
        audience=TEST_AUDIENCE,
        algorithms=("RS256",),
        jwks=TEST_JWKS,
        jwks_url=None,
    )
    app.dependency_overrides[get_auth_config] = lambda: config
    try:
        yield config
    finally:
        app.dependency_overrides.pop(get_auth_config, None)


@pytest.fixture
def user_a_headers(oidc_config) -> dict[str, str]:
    return bearer(make_token(sub="user-a"))


@pytest.fixture
def user_b_headers(oidc_config) -> dict[str, str]:
    return bearer(make_token(sub="user-b"))


def history_items(client: TestClient, headers: dict[str, str]) -> list:
    response = client.get("/api/history", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["items"]
