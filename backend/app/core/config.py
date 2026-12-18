import os
from typing import List, Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Code Complexity Visualizer"
    VERSION: str = "1.0.0"
    ANALYZER_BUILD_ID: Optional[str] = None
    API_V1_PREFIX: str = "/api"

    # Supabase PostgreSQL or fallback SQLite
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "sqlite+pysqlite:///./complexity.db"
    )

    # Allowed CORS Origins
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ]

    # Limits
    MAX_CODE_LENGTH_BYTES: int = 100_000  # ~100KB
    MAX_CODE_LINES: int = 3_000
    # Whole HTTP request body, enforced before JSON decoding. Kept well above
    # MAX_CODE_LENGTH_BYTES because JSON escaping can expand the source text.
    MAX_REQUEST_BODY_BYTES: int = 1_048_576  # 1 MiB
    MAX_BRACKET_NESTING: int = 128

    # Optional default target Python syntax version ('major.minor', e.g. '3.11').
    # When None, SafeASTParser uses the active backend interpreter version.
    DEFAULT_TARGET_PYTHON_VERSION: Optional[str] = None

    # ------------------------------------------------------------------
    # Authentication and authorization
    # ------------------------------------------------------------------
    # Deployment environment. Defaults to "production", so the local
    # development identity mode can never activate by accident: it requires
    # both APP_ENV=development and AUTH_MODE=development to be set explicitly.
    APP_ENV: Literal["production", "development"] = "production"

    # Authentication mode:
    #   "oidc"        - verify provider-issued OIDC/JWT access tokens (default)
    #   "development" - fixed local identity from configuration, local use only
    AUTH_MODE: Literal["oidc", "development"] = "oidc"

    # OIDC bearer-token configuration (provider agnostic, environment driven).
    # The deployment supplies these values; no provider is hardcoded.
    OIDC_ISSUER: Optional[str] = None
    OIDC_AUDIENCE: Optional[str] = None
    OIDC_JWKS_URL: Optional[str] = None
    # Offline/static JWKS document (JSON text). Intended for air-gapped
    # deployments and the automated test suite.
    OIDC_JWKS_JSON: Optional[str] = None
    # Signing algorithms accepted from the issuer. Symmetric algorithms are
    # rejected by the verifier because they enable key-confusion attacks.
    OIDC_ALGORITHMS: List[str] = ["RS256"]
    # Optional provider-specific access-token marker (for example
    # token_use=access). When configured, tokens missing this claim/value
    # (such as ID tokens) are rejected.
    OIDC_ACCESS_TOKEN_CLAIM: Optional[str] = None
    OIDC_ACCESS_TOKEN_VALUE: Optional[str] = None

    # Local development identity. These values come from configuration only;
    # they are never read from request headers or request bodies.
    AUTH_DEV_ISSUER: str = "urn:pycode-workbench:local-dev"
    AUTH_DEV_SUBJECT: str = "local-development-user"
    AUTH_DEV_EMAIL: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


settings = Settings()
