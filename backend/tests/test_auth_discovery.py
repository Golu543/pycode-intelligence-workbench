"""OIDC discovery regression tests for issue #54.

The verifier must not point ``PyJWKClient`` at the discovery endpoint: that
document is metadata, not a JWKS. These tests mock the network and check that
the discovered ``jwks_uri`` is validated and used, and that every malformed or
failed discovery response fails closed.
"""

import json
import urllib.error
from typing import ClassVar

import app.core.auth as auth_module
import jwt
import pytest
from app.core.auth import (
    AuthConfigurationError,
    InvalidCredentialsError,
    load_auth_config,
    reset_jwks_cache,
    verify_access_token,
)
from app.core.config import settings
from auth_test_utils import (
    TEST_AUDIENCE,
    TEST_ISSUER,
    TEST_JWKS,
    bearer,
    make_token,
)
from fastapi.testclient import TestClient

DISCOVERY_URL = f"{TEST_ISSUER}/.well-known/openid-configuration"
DISCOVERED_JWKS_URI = "https://issuer.test.example/oauth/jwks"


class _FakeResponse:
    """Minimal stand-in for the urlopen response object."""

    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _FakeJWKClient:
    """Stand-in for ``jwt.PyJWKClient`` that serves the test signing keys."""

    used_urls: ClassVar[list] = []

    def __init__(self, url, cache_keys=True, **kwargs):
        self.url = url
        _FakeJWKClient.used_urls.append(url)

    def get_signing_key_from_jwt(self, token):
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        for key in TEST_JWKS["keys"]:
            if kid is None or key.get("kid") == kid:
                return jwt.PyJWK(key)
        raise jwt.PyJWKClientError("no matching key")


@pytest.fixture(autouse=True)
def _clean_caches():
    reset_jwks_cache()
    _FakeJWKClient.used_urls = []
    yield
    reset_jwks_cache()
    _FakeJWKClient.used_urls = []


def _use_oidc_settings(monkeypatch, **overrides):
    values = {
        "APP_ENV": "production",
        "AUTH_MODE": "oidc",
        "OIDC_ISSUER": TEST_ISSUER,
        "OIDC_AUDIENCE": TEST_AUDIENCE,
        "OIDC_ALGORITHMS": ["RS256"],
        "OIDC_JWKS_URL": None,
        "OIDC_JWKS_JSON": None,
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setattr(settings, name, value)


def _mock_discovery(monkeypatch, document, requested=None):
    def fake_urlopen(url, timeout=None):
        if requested is not None:
            requested.append((url, timeout))
        body = (
            document if isinstance(document, bytes) else json.dumps(document).encode()
        )
        return _FakeResponse(body)

    monkeypatch.setattr(auth_module.url_request, "urlopen", fake_urlopen)


def _discovery_document(**overrides):
    document = {"issuer": TEST_ISSUER, "jwks_uri": DISCOVERED_JWKS_URI}
    document.update(overrides)
    return document


# ---------------------------------------------------------------------------
# Discovery flow
# ---------------------------------------------------------------------------


def test_default_discovery_resolves_jwks_uri(monkeypatch):
    """Without explicit JWKS configuration the discovered jwks_uri is used."""

    _use_oidc_settings(monkeypatch)
    requested = []
    _mock_discovery(monkeypatch, _discovery_document(), requested)

    config = load_auth_config()

    assert [url for url, _ in requested] == [DISCOVERY_URL]
    assert config.jwks is None
    assert config.jwks_url == DISCOVERED_JWKS_URI


def test_discovery_does_not_use_the_metadata_endpoint_as_jwks_url(monkeypatch):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())

    config = load_auth_config()

    assert config.jwks_url != DISCOVERY_URL
    assert config.jwks_url == DISCOVERED_JWKS_URI


def test_discovery_result_is_cached_between_calls(monkeypatch):
    _use_oidc_settings(monkeypatch)
    requested = []
    _mock_discovery(monkeypatch, _discovery_document(), requested)

    first = load_auth_config()
    second = load_auth_config()

    assert first.jwks_url == second.jwks_url == DISCOVERED_JWKS_URI
    assert len(requested) == 1


def test_discovered_jwks_uri_is_used_to_verify_tokens(monkeypatch):
    """Signing keys are fetched from the discovered jwks_uri, end to end."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())
    monkeypatch.setattr(auth_module, "PyJWKClient", _FakeJWKClient)

    config = load_auth_config()
    claims = verify_access_token(make_token(sub="discovered-user"), config)

    assert claims["sub"] == "discovered-user"
    assert _FakeJWKClient.used_urls == [DISCOVERED_JWKS_URI]


def test_explicit_jwks_url_still_bypasses_discovery(monkeypatch):
    _use_oidc_settings(monkeypatch, OIDC_JWKS_URL=DISCOVERED_JWKS_URI)

    def unexpected_urlopen(*args, **kwargs):  # pragma: no cover - guard
        raise AssertionError("discovery must not run when OIDC_JWKS_URL is set")

    monkeypatch.setattr(auth_module.url_request, "urlopen", unexpected_urlopen)

    config = load_auth_config()

    assert config.jwks_url == DISCOVERED_JWKS_URI
    assert config.jwks is None


def test_explicit_jwks_json_still_bypasses_discovery(monkeypatch):
    _use_oidc_settings(monkeypatch, OIDC_JWKS_JSON=json.dumps(TEST_JWKS))

    def unexpected_urlopen(*args, **kwargs):  # pragma: no cover - guard
        raise AssertionError("discovery must not run when OIDC_JWKS_JSON is set")

    monkeypatch.setattr(auth_module.url_request, "urlopen", unexpected_urlopen)

    config = load_auth_config()

    assert config.jwks_url is None
    assert config.jwks is not None


# ---------------------------------------------------------------------------
# Discovery failures fail closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        b"not json at all",
        b"[]",
        b'"just-a-string"',
        b"\xff\xfe\x00invalid-utf8",
    ],
)
def test_invalid_discovery_document_is_rejected(monkeypatch, body):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, body)

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"issuer": TEST_ISSUER},
        {"jwks_uri": None},
        {"jwks_uri": ""},
        {"jwks_uri": 12345},
        {"jwks_uri": "not a url"},
        {"jwks_uri": "/relative/jwks"},
        {"jwks_uri": "ftp://issuer.test.example/jwks"},
        {"jwks_uri": "http://issuer.test.example/jwks"},
    ],
)
def test_missing_or_invalid_jwks_uri_is_rejected(monkeypatch, document):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, document)

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_discovery_issuer_mismatch_is_rejected(monkeypatch):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(
        monkeypatch,
        _discovery_document(issuer="https://evil.example"),
    )

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


# ---------------------------------------------------------------------------
# The discovery issuer is mandatory and compared exactly
# ---------------------------------------------------------------------------


def test_discovery_issuer_is_required(monkeypatch):
    """A discovery document without an ``issuer`` field must fail closed."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, {"jwks_uri": DISCOVERED_JWKS_URI})

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


@pytest.mark.parametrize(
    "documented_issuer",
    [None, 12345, 12.5, True, [], {}, [TEST_ISSUER], {"issuer": TEST_ISSUER}],
)
def test_discovery_issuer_must_be_a_string(monkeypatch, documented_issuer):
    """A non-string ``issuer`` cannot be verified and must fail closed."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(
        monkeypatch,
        {"issuer": documented_issuer, "jwks_uri": DISCOVERED_JWKS_URI},
    )

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


@pytest.mark.parametrize("documented_issuer", ["", "   ", "\t\n"])
def test_discovery_issuer_must_not_be_empty(monkeypatch, documented_issuer):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(
        monkeypatch,
        {"issuer": documented_issuer, "jwks_uri": DISCOVERED_JWKS_URI},
    )

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_configured_issuer_with_trailing_slash_must_match_exactly(monkeypatch):
    """``issuer/`` and ``issuer`` are different identifiers, not equivalents."""

    _use_oidc_settings(monkeypatch, OIDC_ISSUER=f"{TEST_ISSUER}/")
    _mock_discovery(
        monkeypatch,
        {"issuer": TEST_ISSUER, "jwks_uri": DISCOVERED_JWKS_URI},
    )

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_documented_issuer_with_trailing_slash_must_match_exactly(monkeypatch):
    """The reverse direction is also rejected, not normalised."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(
        monkeypatch,
        {"issuer": f"{TEST_ISSUER}/", "jwks_uri": DISCOVERED_JWKS_URI},
    )

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_exact_issuer_match_is_accepted(monkeypatch):
    """The exact match still resolves the advertised ``jwks_uri``."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document(issuer=TEST_ISSUER))

    config = load_auth_config()

    assert config.issuer == TEST_ISSUER
    assert config.jwks_url == DISCOVERED_JWKS_URI


@pytest.mark.parametrize(
    "document",
    [
        {"jwks_uri": DISCOVERED_JWKS_URI},
        {"issuer": None, "jwks_uri": DISCOVERED_JWKS_URI},
        {"issuer": "", "jwks_uri": DISCOVERED_JWKS_URI},
        {"issuer": TEST_ISSUER + "/", "jwks_uri": DISCOVERED_JWKS_URI},
    ],
)
def test_rejected_discovery_document_cannot_authenticate_user(
    client: TestClient, monkeypatch, document
):
    """A discovery document with an unusable issuer yields 503, never identity."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, document)

    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Authentication is not configured for this deployment."
    )


@pytest.mark.parametrize("status_code", [400, 401, 404, 500, 503])
def test_discovery_http_error_is_rejected(monkeypatch, status_code):
    _use_oidc_settings(monkeypatch)

    def fake_urlopen(url, timeout=None):
        raise urllib.error.HTTPError(url, status_code, "error", {}, None)

    monkeypatch.setattr(auth_module.url_request, "urlopen", fake_urlopen)

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_discovery_non_200_status_is_rejected(monkeypatch):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(json.dumps(_discovery_document()).encode(), status=204)

    monkeypatch.setattr(auth_module.url_request, "urlopen", fake_urlopen)

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("connection refused"),
        urllib.error.URLError("temporary failure in name resolution"),
        TimeoutError("timed out"),
    ],
)
def test_discovery_network_failure_is_rejected(monkeypatch, error):
    _use_oidc_settings(monkeypatch)

    def fake_urlopen(url, timeout=None):
        raise error

    monkeypatch.setattr(auth_module.url_request, "urlopen", fake_urlopen)

    with pytest.raises(AuthConfigurationError):
        load_auth_config()


def test_jwks_retrieval_failure_rejects_the_token(monkeypatch):
    """A failing discovered JWKS endpoint must not authenticate the token."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())

    class _FailingJWKClient(_FakeJWKClient):
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientConnectionError("jwks endpoint unreachable")

    monkeypatch.setattr(auth_module, "PyJWKClient", _FailingJWKClient)

    config = load_auth_config()
    with pytest.raises(InvalidCredentialsError):
        verify_access_token(make_token(sub="user-a"), config)


def test_jwks_parsing_failure_rejects_the_token(monkeypatch):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())

    class _BrokenJWKClient(_FakeJWKClient):
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientError("could not parse a signing key")

    monkeypatch.setattr(auth_module, "PyJWKClient", _BrokenJWKClient)

    config = load_auth_config()
    with pytest.raises(InvalidCredentialsError):
        verify_access_token(make_token(sub="user-a"), config)


def test_invalid_discovery_response_cannot_authenticate_user(
    client: TestClient, monkeypatch
):
    """A broken discovery document yields 503, not an unverified identity."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, b"<html>not metadata</html>")

    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Authentication is not configured for this deployment."
    )


def test_missing_jwks_uri_cannot_authenticate_user(client: TestClient, monkeypatch):
    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, {"issuer": TEST_ISSUER})

    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 503


def test_discovery_path_authenticates_user(client: TestClient, monkeypatch):
    """The positive path: discovered jwks_uri verifies a real request."""

    _use_oidc_settings(monkeypatch)
    _mock_discovery(monkeypatch, _discovery_document())
    monkeypatch.setattr(auth_module, "PyJWKClient", _FakeJWKClient)

    response = client.get("/api/history", headers=bearer(make_token(sub="user-a")))

    assert response.status_code == 200
    assert response.json()["items"] == []
